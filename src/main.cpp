//TWEAKABLE PARAMETERS

#define ToF_Sharpness 20
#define GyroFullScale 500
#define AccFullScale 8
#define USE_ACCELEROMETER true

#define max_leaf 12
#define POINT_PLANE_MAX_STDEVS 2
#define MAX_MAH_SQR 12.6
#define DO_ALIGN false

//GLOBALS AND LIBRARIES

#include <nanoflann.hpp>
#include <Arduino.h>
#include <vector>
#include <random>
#include <ArduinoEigen.h>

#define watchdog_delay pdMS_TO_TICKS(1)

static SemaphoreHandle_t inertialDataMutex;
static SemaphoreHandle_t i2cMutex;

#include <support/serial_write.h>

#include <support/utils.h>
PointCloud<float> cloud;
using my_kd_tree_t = nanoflann::KDTreeSingleIndexDynamicAdaptor<
        nanoflann::L2_Simple_Adaptor<float, PointCloud<float>>, PointCloud<float>, 3 /* dim */
        >;
my_kd_tree_t tree_index(3, cloud, max_leaf);

#include <LSM6DSO32Sensor.h>

#define IMU_I2C Wire
#define IMU_I2C_MAX_FREQ 400000
LSM6DSO32Sensor AccGyr(&IMU_I2C);
#define gravAccel 9.8066

#include <SparkFun_VL53L5CX_Library.h>
#include <Wire.h>
SparkFun_VL53L5CX ToF;
#define ToFWidth 8


#include <support/plane.h>
#include <support/constraint.h>

int iteration = 0;
std::vector<plane> allPlanes;

std::vector<Eigen::Vector3f> path;
std::vector<Eigen::Quaternionf> orientPath;
std::vector<Eigen::Matrix<float, 6, 6>> pathCovariances;
std::vector<constraint> allConstraints;

Eigen::Quaterniond Orientation(1.0, 0.0, 0.0, 0.0);
Eigen::Vector3d position(0.0, 0.0, 0.0);

static void imuIntegrator(Eigen::Vector3d accOffset, Eigen::Vector3d accVari, Eigen::Vector3d gyroOffset, Eigen::Vector3d gyroVari) {
  unsigned long startTime = micros();
  unsigned long elapsedTimeMicros;
  double elapsedTimeSeconds;
  
  Eigen::Vector3d velocity(0.0, 0.0, 0.0);
  
  for(;;) {
    vTaskDelay(watchdog_delay);
    digitalWrite(LED_BUILTIN, (millis() / 1000) % 2);
    
    elapsedTimeMicros = micros() - startTime;
    elapsedTimeSeconds = double(elapsedTimeMicros) / 1000000.0;
    startTime = micros();

    int32_t gyro[3];
    xSemaphoreTake(i2cMutex, portMAX_DELAY);
    AccGyr.Get_G_Axes(gyro);
    xSemaphoreGive(i2cMutex);
    Eigen::Vector3d gyroscope = {static_cast<double>(gyro[0]), static_cast<double>(gyro[1]), static_cast<double>(gyro[2])};
    gyroscope += gyroOffset;
    double radConvert = elapsedTimeSeconds * (0.001) * (PI/180.0);
    Eigen::Vector3d dAngleHalf = gyroscope * radConvert * (0.5);
    xSemaphoreTake(inertialDataMutex, portMAX_DELAY);
    Orientation *= Eigen::Quaterniond(cos(dAngleHalf.norm()), sin(dAngleHalf[0]), 
                                      sin(dAngleHalf[1]), sin(dAngleHalf[2]));
    Orientation.normalize();
    xSemaphoreGive(inertialDataMutex);

    int32_t acc[3];
    xSemaphoreTake(i2cMutex, portMAX_DELAY);
    AccGyr.Get_X_Axes(acc);
    xSemaphoreGive(i2cMutex);
    Eigen::Vector3d accelerometer = {static_cast<double>(acc[0]), static_cast<double>(acc[1]), static_cast<double>(acc[2])};
    accelerometer = (accelerometer + accOffset) * gravAccel/1000;
    xSemaphoreTake(inertialDataMutex, portMAX_DELAY);
    Eigen::Vector3d trueAccel(Orientation * accelerometer);
    trueAccel[2] -= gravAccel;
    velocity += trueAccel * elapsedTimeSeconds;
    position += velocity * elapsedTimeSeconds;

    std::vector<float> inertialUpdateData = {
      static_cast<float>(Orientation.w()), static_cast<float>(Orientation.x()), static_cast<float>(Orientation.y()), static_cast<float>(Orientation.z()),
      static_cast<float>(position[0]), static_cast<float>(position[1]), static_cast<float>(position[2]),
      static_cast<float>(velocity[0]), static_cast<float>(velocity[1]), static_cast<float>(velocity[2]),
      static_cast<float>(elapsedTimeSeconds * 1000.0)
    };
    xSemaphoreGive(inertialDataMutex);
    serial_write("inertialUpdate: ", inertialUpdateData);
  }
}



static void makePlaneConstraint(Eigen::Vector<float, 6> mean, Eigen::Matrix<float, 6, 6> covariance, int pastIteration, int newIteration) {
  
}

static float computeMahalanobisSqr(Eigen::Vector<float, 6> mean, Eigen::Matrix<float, 6, 6> covariance) {
  Eigen::LLT<Eigen::Matrix<float, 6, 6>> llt(covariance);
  return mean.dot(llt.solve(mean));
}

static boolean doConstrain(plane pastPlaneGlobal, plane newPlaneGlobal) {
  float dAngleRad = std::acos(std::abs(pastPlaneGlobal.getUnitNorm().dot(newPlaneGlobal.getUnitNorm())));
  if (dAngleRad >= HALF_PI) { //Quarters the possibilities immediately with low compute
    return false;
  }
  Eigen::Quaternionf normalMappingQuaternion = Eigen::Quaternionf::FromTwoVectors(newPlaneGlobal.getUnitNorm(), pastPlaneGlobal.getUnitNorm());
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
  plane outputPlane (quaternion * inputPlane.getCov(), (quaternion * inputPlane.getMean()) + position, inputPlane.getIteration());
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

#define RANSAC_FAIL -1
static plane runRANSAC(std::array<std::uniform_int_distribution<int>, 3> distributions, std::mt19937 gen, std::vector<ptWithDeviation>& localCloud, int ptCount) {
  std::vector<Eigen::Vector3f> randPts;
  std::vector<int> rands;
  for (auto& dist : distributions) {
    int rand = dist(gen);
    for (const auto& prevRand : rands) {
      rand += int(rand >= prevRand);
    }
    randPts.push_back(localCloud[rand].vec);
  }
  Eigen::Vector3f unitNormal = (randPts[0]-randPts[1]).cross(randPts[0]-randPts[2]).normalized();

  std::vector<int> planeMatches;
  for (int i = 0; i < ptCount; i++) {
    float normDist = std::abs((localCloud[i].vec-randPts[0]).dot(unitNormal));
    if (normDist < POINT_PLANE_MAX_STDEVS * localCloud[i].deviation) {
      planeMatches.push_back(i);
    }
  }
  int matches = planeMatches.size();
  if (matches >= 12) {
    Eigen::Vector3f mean;
    Eigen::Matrix3f covariance;
    for (int i = 0; i < matches; ++i) {
      Eigen::Vector3f diff = localCloud[planeMatches[i]].vec - mean;
      mean += diff / (i + 1);
      covariance += diff * diff.transpose() * i / (i + 1);
    }
    covariance = covariance/(matches-1);
    plane newPlane(covariance, mean, iteration);
    Eigen::Vector3f globalPos = newPlane.getMean() + position.cast<float>();
    cloud.pts.push_back({globalPos.x(), globalPos.y(), globalPos.z()});
    std::sort(planeMatches.rbegin(), planeMatches.rend());
    for (int index : planeMatches) {
      if (index < localCloud.size()) {
        localCloud.erase(localCloud.begin() + index);
      }
    }
    return newPlane;
  }
  plane newPlane (Eigen::Matrix3f::Zero(), Eigen::Vector3f::Zero(), RANSAC_FAIL);
  return newPlane;
}

static std::array<std::uniform_int_distribution<int>, 3> makeIntDistros(int ptCount) {
  std::uniform_int_distribution<int> distribOne(0, ptCount-1);
  std::uniform_int_distribution<int> distribTwo(0, ptCount-2);
  std::uniform_int_distribution<int> distribThree(0, ptCount-3);
  return {distribOne, distribTwo, distribThree};
}

// Very adapted from https://github.com/ferrolho/VL53L5CX-BNO08X-viewer/
static std::vector<ptWithDeviation> interpretDistances(VL53L5CX_ResultsData distData, std::array<int, 64>& pdist) {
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
        double st_ray_dir_x = -std::cos(yaw_rad) * std::cos(pitch_rad) / std::sin(pitch_rad);
        double st_ray_dir_y = std::sin(yaw_rad) * std::cos(pitch_rad) / std::sin(pitch_rad);
        ptWithDeviation point;
        point.vec = Eigen::Vector3f({static_cast<float>(st_ray_dir_y * distMeters), static_cast<float>(st_ray_dir_x * distMeters), static_cast<float>(distMeters)});
        point.deviation = distData.range_sigma_mm[x+y] * MMtoM;
        localCloud.push_back(point);
        pdist[x+y] = distMeters;
      }
    }
  }
  return localCloud;
}

static void advanceIteration() {
  path.push_back(position.cast<float>());
  orientPath.push_back(Orientation.cast<float>());
  iteration = path.size() - 1;
}

static void runMatching(std::array<int, 64>& pdist) {
  vTaskDelay(watchdog_delay);
  VL53L5CX_ResultsData distData;
  xSemaphoreTake(i2cMutex, portMAX_DELAY);
  if (ToF.isDataReady() && ToF.getRangingData(&distData)) {
    xSemaphoreGive(i2cMutex);
    serial_write("ToF Data read");
  } else {
    xSemaphoreGive(i2cMutex);
    return;
  }
  advanceIteration();
  std::vector<ptWithDeviation> localCloud = interpretDistances(distData, pdist);
  int ptCount = localCloud.size();
  int n = 0;
  int startCloudSize = cloud.kdtree_get_point_count();
  std::random_device randDevice;
  std::mt19937 gen(randDevice());
  std::array<std::uniform_int_distribution<int>, 3> distributions = makeIntDistros(ptCount);
  while (n < 2 * pow(ptCount, 2)) {
    n++;
    plane newPlane = runRANSAC(distributions, gen, localCloud, ptCount);
    if (newPlane.getIteration() != RANSAC_FAIL) {
      n = 0;
      allPlanes.push_back(newPlane);
      ptCount = localCloud.size();
      distributions = makeIntDistros(ptCount);
      plane globalizedNewPlane = globalizePlane(newPlane);
      constrainByPlane(globalizedNewPlane);
    }
  }
  int endCloudSize = cloud.kdtree_get_point_count();
  if (endCloudSize != startCloudSize) {
    tree_index.addPoints(startCloudSize, endCloudSize-1);
  }
}

static void surfaceMatcher(void * pvParameters) {
  std::array<int, 64> pdist{};
  for(;;) {
    runMatching(pdist);
  }
}

static void aligner(void * pvParameters) {
  for(;;) {
    vTaskDelay(watchdog_delay);
    if (!cloud.pts.empty()) {
      Eigen::MatrixXd A = Eigen::MatrixXd::Zero(64, 6);
      Eigen::VectorXd b = Eigen::VectorXd::Zero(64);
      int n = 0;
      if (A.rows() == 0 || A.cols() == 0 || !A.allFinite() || A.cwiseAbs().maxCoeff() == 0.0) {
        //serial_write("Constraint Solver Edge Case");
      } else {
        A.conservativeResize(n, 6);
        b.conservativeResize(n);
        Eigen::VectorXd x_opt = Eigen::pseudoInverse(A)*b;
      }
    }
  }
}

// INITIALIZATION CODE

TaskHandle_t Core0Task;
TaskHandle_t matchTask;
TaskHandle_t Core1Task;
TaskHandle_t SerialLog;

#define gravMilliGs 1000.0
static void imuCalibrator(void * pvParameters) {
  unsigned long calibratorStartTime = micros();
  int n = 0;
  Eigen::Vector3d accMean = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyroMean = Eigen::Vector3d::Zero();
  Eigen::Vector3d accM2 = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyroM2 = Eigen::Vector3d::Zero();
  while((micros() - calibratorStartTime)/1000000.0 < 8.0) {
    vTaskDelay(watchdog_delay);
    n++;
    int32_t acc[3];
    AccGyr.Get_X_Axes(acc);
    Eigen::Vector3d accelerometer = {static_cast<double>(acc[0]), static_cast<double>(acc[1]), static_cast<double>(acc[2])};
    accelerometer[2] -= gravMilliGs;
    Eigen::Vector3d accDelta = accelerometer - accMean;
    accMean += accDelta / n;
    accM2 += (accelerometer - accMean).cwiseProduct(accDelta);
    int32_t gyro[3];
    AccGyr.Get_G_Axes(gyro);
    Eigen::Vector3d gyroscope = {static_cast<double>(gyro[0]), static_cast<double>(gyro[1]), static_cast<double>(gyro[2])};
    Eigen::Vector3d gyroDelta = gyroscope - gyroMean;
    gyroMean += gyroDelta / n;
    gyroM2 += (gyroscope - gyroMean).cwiseProduct(gyroDelta);
  }
  Eigen::Vector3d accOffset = -accMean;
  Eigen::Vector3d accVari = accM2 / (n-1);
  Eigen::Vector3d gyroOffset = -gyroMean;
  Eigen::Vector3d gyroVari = gyroM2 / (n-1);
  xTaskCreatePinnedToCore(
    surfaceMatcher,
    "matchTask",
    8192,
    NULL,
    3,
    &matchTask,
    1
  );
  xTaskCreatePinnedToCore(
    aligner,
    "Core0Task",
    32768,
    NULL,
    3,
    &Core0Task,
    0
  );
  xTaskCreatePinnedToCore(
    SerialLogger,
    "SerialLog",
    4096,
    NULL,
    2,
    &SerialLog,
    1
  );
  return imuIntegrator(accOffset, accVari, gyroOffset, gyroVari);
}

void setup() {
  delay(5);
  pinMode(LED_BUILTIN, OUTPUT);

  Serial.begin(115200);
  delay(20);
  while (!Serial) {
    delay(10);
  }
  Serial.write("Setting up...");

  IMU_I2C.begin();
  AccGyr.begin();
  AccGyr.Enable_X();
  AccGyr.Enable_G();
  AccGyr.Set_G_FS(GyroFullScale);
  AccGyr.Set_X_FS(AccFullScale);
  AccGyr.Set_X_ODR(208.0f);
  AccGyr.Set_G_ODR(208.0f);
  delay(20);

  Wire.begin();
  Wire.setClock(IMU_I2C_MAX_FREQ);
  Serial.println("Initializing sensor board. This can take up to 10s. Please wait.");
  if (ToF.begin() == false) {
    Serial.println(F("ToF Sensor not found - check your wiring. Freezing"));
    while (1); 
  }
  ToF.setSharpenerPercent(ToF_Sharpness);
  ToF.setResolution(std::pow(ToFWidth, 2));
  ToF.setRangingFrequency(15);
  ToF.startRanging();
  dump_mem_usage();
  delay(1);
  inertialDataMutex = xSemaphoreCreateMutex();
  i2cMutex = xSemaphoreCreateMutex();
  
  xTaskCreatePinnedToCore(
    imuCalibrator,
    "InitTask",
    8192,
    NULL,
    2,
    &Core1Task,
    0
  );
}

void loop() {}