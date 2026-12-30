#include <ArduinoEigen.h>

Eigen::JacobiSVD<Eigen::Matrix3f> svd(3, 3, Eigen::ComputeFullU);

class plane{
    public:
        plane(Eigen::Matrix3f cov, Eigen::Vector3f meanIn, int i);
        ~plane();
        Eigen::Matrix3f getCov();
        Eigen::Vector3f getMean();
        Eigen::Vector3f getDescendingDimensions();
        Eigen::Vector3f getUnitNormal();
        float getRectPrismVolume();
        int getIteration();
        std::vector<float> getSerialData();
    private:
        std::array<float, 6> covariances;
        Eigen::Vector3f mean;
        int iteration;
};

float plane::getRectPrismVolume() {
  return std::abs(getCov().determinant());
}

Eigen::Vector3f plane::getUnitNormal() {
  svd.compute(getCov());
  return (svd.matrixU().col(2));
}

Eigen::Vector3f plane::getDescendingDimensions() {
  svd.compute(getCov());
  Eigen::Vector3f variances = svd.singularValues();
  return {sqrt(variances.x()), sqrt(variances.y()), sqrt(variances.z())};
}

Eigen::Matrix3f decompressCov(std::array<float, 6> compressed) {
  float terms[9] = {
    compressed[0], compressed[1], compressed[2], 
    compressed[1], compressed[3], compressed[4],
    compressed[2], compressed[4], compressed[5]};
  return Eigen::Map<Eigen::Matrix3f>(terms);
}
std::array<float, 6> compressCov(Eigen::Matrix3f uncompressed) {
  return {uncompressed(0, 0), uncompressed(0, 1), uncompressed(0, 2), uncompressed(1, 1), uncompressed(1, 2), uncompressed(2, 2)};
}

plane::plane(Eigen::Matrix3f cov, Eigen::Vector3f meanIn, int i) {
    covariances = compressCov(cov);
    mean = meanIn;
    iteration = i;
}

plane::~plane(){}

Eigen::Matrix3f plane::getCov() {
    return decompressCov(covariances);
}

Eigen::Vector3f plane::getMean() {
    return mean;
}

int plane::getIteration() {
    return iteration;
}

std::vector<float> plane::getSerialData() {
  Eigen::Matrix3f decompressedCovs = decompressCov(covariances);
  std::vector<float> serialData = {
    mean.x(), mean.y(), mean.z(),
    decompressedCovs(0), decompressedCovs(1), decompressedCovs(2), 
    decompressedCovs(3), decompressedCovs(4), decompressedCovs(5), 
    decompressedCovs(6), decompressedCovs(7), decompressedCovs(8) 
  };
  return serialData;
}