#include <random>

static void makePlaneConstraint(Eigen::Vector<float, 6> mean, Eigen::Matrix<float, 6, 6> covariance, int pastIteration, int newIteration) {
  
}

static float computeMahalanobisSqr(Eigen::Vector<float, 6> mean, Eigen::Matrix<float, 6, 6> covariance) {
  Eigen::LLT<Eigen::Matrix<float, 6, 6>> llt(covariance);
  return mean.dot(llt.solve(mean));
}

static boolean doConstrain(plane pastPlaneGlobal, plane newPlaneGlobal) {
  float dAngleRad = std::acos(std::abs(pastPlaneGlobal.getUnitNormal().dot(newPlaneGlobal.getUnitNormal())));
  if (dAngleRad >= HALF_PI) { //Quarters the possibilities immediately with low compute
    return false;
  }
  Eigen::Quaternionf normalMappingQuaternion = Eigen::Quaternionf::FromTwoVectors(newPlaneGlobal.getUnitNormal(), pastPlaneGlobal.getUnitNormal());
  Eigen::Matrix<float, 6, 6> planeCovs = Eigen::Matrix<float, 6, 6>::Zero();
  planeCovs.topLeftCorner(3, 3) = newPlaneGlobal.getCov() + pastPlaneGlobal.getCov();
  Eigen::Matrix<float, 6, 6> covarianceSum = pathCovariances[newPlaneGlobal.getIteration()] + pathCovariances[pastPlaneGlobal.getIteration()] + planeCovs;
  Eigen::Vector<float, 6> mean;
  mean << (newPlaneGlobal.getMean() - pastPlaneGlobal.getMean()), (normalMappingQuaternion.toRotationMatrix().eulerAngles(2, 1, 0));
  if (computeMahalanobisSqr(mean, covarianceSum) <= MAX_MAH_SQR) {
    makePlaneConstraint(mean, covarianceSum, pastPlaneGlobal.getIteration(), newPlaneGlobal.getIteration());
    return true;
  }
  return false;
}

static plane globalizePlane(plane inputPlane) {
  Eigen::Quaternionf quaternion = orientPath[inputPlane.getIteration()];
  Eigen::Vector3f position = path[inputPlane.getIteration()];
  Eigen::Matrix3f quat = quaternion.toRotationMatrix();
  plane outputPlane (quat * inputPlane.getCov() * quat.transpose(), quaternion * inputPlane.getMean() + position, inputPlane.getIteration());
  return outputPlane;
}

#define CLOSE_PLANE_COUNT 25
static void constrainByPlane(plane newPlaneGlobal) {
  if (!cloud.pts.empty()) {
    Eigen::Vector3f globalMean = newPlaneGlobal.getMean();
    const float query_pt[3] = {globalMean.x(), globalMean.y(), globalMean.z()};
    unsigned int ret_index[CLOSE_PLANE_COUNT];
    float out_dist_sqr[CLOSE_PLANE_COUNT];
    nanoflann::KNNResultSet<float> resultSet(CLOSE_PLANE_COUNT);
    resultSet.init(ret_index, out_dist_sqr);

    tree_index.findNeighbors(resultSet, query_pt);
    for (const auto& index : ret_index) {
      plane pastPlaneGlobal = globalizePlane(allPlanes[index]);
      doConstrain(pastPlaneGlobal, newPlaneGlobal);
    }
  }
}

struct ptWithDeviation {
  Eigen::Vector3f vec;
  double deviation;
};

static void usePlane(plane newPlane, std::vector<int> planeMatches, std::vector<ptWithDeviation>& localCloud) {
  Eigen::Vector3f globalPos = newPlane.getMean() + position.cast<float>();
  cloud.pts.push_back({globalPos.x(), globalPos.y(), globalPos.z()});
  std::sort(planeMatches.rbegin(), planeMatches.rend());
  for (int index : planeMatches) {
    if (index < localCloud.size()) {
      localCloud.erase(localCloud.begin() + index);
    }
  }
  allPlanes.push_back(newPlane);
  plane globalizedNewPlane = globalizePlane(newPlane);
  std::vector<float> serialData = globalizedNewPlane.getSerialData();
  serial_write("planeUpdate: ", serialData);
  //constrainByPlane(globalizedNewPlane);
}

static std::array<std::uniform_int_distribution<int>, 3> makeIntDistros(int ptCount) {
  std::uniform_int_distribution<int> distribOne(0, ptCount-1);
  std::uniform_int_distribution<int> distribTwo(0, ptCount-2);
  std::uniform_int_distribution<int> distribThree(0, ptCount-3);
  return {distribOne, distribTwo, distribThree};
}

static std::array<Eigen::Vector3f, 3> getRandomPoints(std::vector<ptWithDeviation> localCloud) {
  static std::minstd_rand gen(std::random_device{}());
  std::array<std::uniform_int_distribution<int>, 3> distros = makeIntDistros(localCloud.size());
  std::array<Eigen::Vector3f, 3> randPts;
  std::array<int, 3> rands = {-1, -1, -1};
  int i = 0;
  for (auto& dist : distros) {
    int rand = dist(gen);
    for (const auto& prevRand : rands) {
      if ((prevRand != -1) && (rand >= prevRand)) {
        rand++;
      }
    }
    rands[i] = rand;
    randPts[i] = localCloud[rand].vec;
    i++;
  }
  return randPts;
}

struct returnRANSAC {
  plane storedPlane;
  float score;
  std::vector<int> planeMatches;
  returnRANSAC(plane planeIn, float scoreIn, std::vector<int> planeMatchesIn) : storedPlane(planeIn), score(scoreIn), planeMatches(planeMatchesIn) {}
};

#define MIN_SCORE 1000000
#define MIN_MATCHES 12
static returnRANSAC runRANSAC(std::vector<ptWithDeviation>& localCloud) {
  static const plane failPlane (Eigen::Matrix3f::Zero(), Eigen::Vector3f::Zero(), 0);
  static const returnRANSAC fail (failPlane, 0, {});
  if (localCloud.size() < MIN_MATCHES) {
    return fail;
  }
  std::array<Eigen::Vector3f, 3> randPts = getRandomPoints(localCloud);
  Eigen::Vector3f unitNormal = (randPts[0]-randPts[1]).cross(randPts[0]-randPts[2]).normalized();

  std::vector<int> planeMatches;
  for (int i = 0; i < localCloud.size(); i++) {
    float normDist = std::abs((localCloud[i].vec-randPts[0]).dot(unitNormal));
    if (normDist < POINT_PLANE_MAX_STDEVS * localCloud[i].deviation) {
      planeMatches.push_back(i);
    }
  }
  int matches = planeMatches.size();
  if (matches >= MIN_MATCHES) {
    Eigen::Vector3f mean = Eigen::Vector3f::Zero();
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    for (int i = 0; i < matches; ++i) {
      Eigen::Vector3f diff = localCloud[planeMatches[i]].vec - mean;
      mean += diff / (i + 1);
      covariance += diff * diff.transpose() * i / (i + 1);
    }
    covariance = covariance/(matches-1);
    plane newPlane(covariance, mean, iteration);
    if (newPlane.getDescendingDimensions()[2] > 0.01) {
      return fail;
    }
    float score = float(matches) * (newPlane.getDescendingDimensions()[1]/newPlane.getDescendingDimensions()[0])/ max(newPlane.getRectPrismVolume(), float(0.00001));
    returnRANSAC scoredNew (newPlane, score, planeMatches);
    return scoredNew;
  }
  return fail;
}

static int ransacIterations(int cloudSize) {
  return cloudSize;
}

static void sendCloudData(std::vector<ptWithDeviation> cloud) {
  std::vector<float> binaryData;
  for (ptWithDeviation pt : cloud) {
    Eigen::Vector3f vector = static_cast<Eigen::Quaternionf>(Orientation) * pt.vec;
    binaryData.push_back(vector.x());
    binaryData.push_back(vector.y());
    binaryData.push_back(vector.z());
  }
  serial_write("recentCloud: ", binaryData);
}

// Very adapted from https://github.com/ferrolho/VL53L5CX-BNO08X-viewer/
static std::vector<ptWithDeviation> interpretDistances(VL53L5CX_ResultsData distData) {
  static std::array<int, 64> pdist{};
  constexpr double ST_PITCH_ANGLES_DEG[64] = {
    59.00, 64.00, 67.50, 70.00, 70.00, 67.50, 64.00, 59.00,
    64.00, 70.00, 72.90, 74.90, 74.90, 72.90, 70.00, 64.00,
    67.50, 72.90, 77.40, 80.50, 80.50, 77.40, 72.90, 67.50,
    70.00, 74.90, 80.50, 85.75, 85.75, 80.50, 74.90, 70.00,
    70.00, 74.90, 80.50, 85.75, 85.75, 80.50, 74.90, 70.00,
    67.50, 72.90, 77.40, 80.50, 80.50, 77.40, 72.90, 67.50,
    64.00, 70.00, 72.90, 74.90, 74.90, 72.90, 70.00, 64.00,
    59.00, 64.00, 67.50, 70.00, 70.00, 67.50, 64.00, 59.00,
  };
  constexpr double ST_YAW_ANGLES_DEG[64] = {
    135.00, 125.40, 113.20,  98.13,  81.87,  66.80,  54.60,  45.00,
    144.60, 135.00, 120.96, 101.31,  78.69,  59.04,  45.00,  35.40,
    156.80, 149.04, 135.00, 108.45,  71.55,  45.00,  30.96,  23.20,
    171.87, 168.69, 161.55, 135.00,  45.00,  18.45,  11.31,   8.13,
    188.13, 191.31, 198.45, 225.00, 315.00, 341.55, 348.69, 351.87,
    203.20, 210.96, 225.00, 251.55, 288.45, 315.00, 329.04, 336.80,
    215.40, 225.00, 239.04, 258.69, 281.31, 300.96, 315.00, 324.60,
    225.00, 234.60, 246.80, 261.87, 278.13, 293.20, 305.40, 315.00,
  };
  std::vector<ptWithDeviation> localCloud;
  for (int y = 0 ; y <= ToFWidth * (ToFWidth - 1) ; y += ToFWidth) {
    for (int x = ToFWidth - 1 ; x >= 0 ; x--) {
      constexpr double MMtoM = 0.001;
      double distMeters = distData.distance_mm[x + y] * MMtoM;
      if (pdist[x+y] != distMeters && distMeters != 0 && (distData.target_status[x+y] == 5 || distData.target_status[x+y] == 9)) {
        double pitch_rad = ST_PITCH_ANGLES_DEG[63-(x+y)] * DEG_TO_RAD;
        double yaw_rad = ST_YAW_ANGLES_DEG[63-(x+y)] * DEG_TO_RAD;
        double st_ray_dir_x = std::cos(yaw_rad) * std::cos(pitch_rad) / std::sin(pitch_rad);
        double st_ray_dir_y = std::sin(yaw_rad) * std::cos(pitch_rad) / std::sin(pitch_rad);
        ptWithDeviation point;
        Eigen::Vector3d doubleVec({st_ray_dir_y * distMeters, st_ray_dir_x * distMeters, distMeters});
        point.vec = doubleVec.cast<float>();
        point.deviation = distData.range_sigma_mm[x+y] * MMtoM;
        localCloud.push_back(point);
        pdist[x+y] = distMeters;
      }
    }
  }
  return localCloud;
}

static bool advanceIteration() {
  if (xSemaphoreTake(locationsMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
    serial_write("advanceIteration failed to access locationsMutex within 100ms");
    return false;
  }
  path.push_back(position.cast<float>());
  orientPath.push_back(Orientation.cast<float>());
  iteration = path.size() - 1;
  xSemaphoreGive(locationsMutex);
  return true;
}

static void runMatching() {
  vTaskDelay(watchdog_delay);
  VL53L5CX_ResultsData distData;
  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
    serial_write("runMatching failed to access i2cMutex within 100ms");
    return;
  }
  if (ToF.isDataReady() && ToF.getRangingData(&distData)) {
    xSemaphoreGive(i2cMutex);
    if (DEBUG_PRINTS) {
      serial_write("ToF Data read");
    }
  } else {
    xSemaphoreGive(i2cMutex);
    return;
  }
  if (!advanceIteration()) {
    return;
  }
  std::vector<ptWithDeviation> localCloud = interpretDistances(distData);
  sendCloudData(localCloud);
  plane nullPlane (Eigen::Matrix3f::Zero(), Eigen::Vector3f::Zero(), 0);
  returnRANSAC bestScore (nullPlane, MIN_SCORE, {});
  int n = 0;
  int startCloudSize = cloud.kdtree_get_point_count();
  if (DEBUG_PRINTS) {
    serial_write("size " + String(localCloud.size()));
  }
  while (n < ransacIterations(localCloud.size())) {
    n++;
    returnRANSAC newPlane = runRANSAC(localCloud);
    if (newPlane.score > bestScore.score) {
      bestScore = newPlane;
    }
    if (bestScore.score > MIN_SCORE && n >= ransacIterations(localCloud.size())) {
      int prevSize = localCloud.size();
      usePlane(bestScore.storedPlane, bestScore.planeMatches, localCloud);
      if (DEBUG_PRINTS) {
        serial_write("new size " + String(localCloud.size()));
        serial_write("score " + String(bestScore.score));
      }
      if (prevSize >= localCloud.size()) {
        if (localCloud.size() > MIN_MATCHES) {
          n = 0;
        }
      } else {
        if (DEBUG_PRINTS) {
          serial_write("previous size = " + String(prevSize));
          serial_write("current size  = " + String(localCloud.size()));
        }
      }
    }
  }
  if (DEBUG_PRINTS) {
    serial_write("end size " + String(localCloud.size()));
  }
  int endCloudSize = cloud.kdtree_get_point_count();
  if (endCloudSize != startCloudSize) {
    tree_index.addPoints(startCloudSize, endCloudSize-1);
  }
}

static void surfaceMatcher(void * pvParameters) {
  for(;;) {
    runMatching();
  }
}