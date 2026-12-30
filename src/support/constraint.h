#include <ArduinoEigen.h>

class constraint {
    public:
        constraint(Eigen::Matrix<float, 6, 6> covarianceIn, Eigen::Vector<float, 6> meanIn, int newIterationIn, int pastIterationIn);
        constraint(plane pastPlane, plane newPlane, Eigen::Matrix<float, 6, 6> extraCovs);
        ~constraint();
        float getPathlessMahalanobisSqr();
        Eigen::Matrix<float, 6, 6> getCovariance();
        Eigen::Vector<float, 6> getMean();
        int getNewIteration();
        int getPastIteration();
    private:
        Eigen::Matrix<float, 6, 6> covariance;
        Eigen::Vector<float, 6> mean;
        int newIteration;
        int pastIteration;
};

constraint::constraint(Eigen::Matrix<float, 6, 6> covarianceIn, Eigen::Vector<float, 6> meanIn, int newIterationIn, int pastIterationIn) {
    covariance = covarianceIn;
    mean = meanIn;
    newIteration = newIterationIn;
    pastIteration = pastIterationIn;
}

constraint::constraint(plane pastPlane, plane newPlane, Eigen::Matrix<float, 6, 6> extraCovs = Eigen::Matrix<float, 6, 6>::Zero()) {
    Eigen::Quaternionf normalMappingQuaternion = Eigen::Quaternionf::FromTwoVectors(newPlane.getUnitNormal(), pastPlane.getUnitNormal());
    Eigen::Matrix<float, 6, 6> planeCovs = Eigen::Matrix<float, 6, 6>::Zero();
    planeCovs.topLeftCorner(3, 3) = newPlane.getCov() + pastPlane.getCov();
    Eigen::Matrix<float, 6, 6> covarianceSum = extraCovs + planeCovs;
    Eigen::Vector<float, 6> meanIn;
    meanIn << (newPlane.getMean() - pastPlane.getMean()), (normalMappingQuaternion.toRotationMatrix().eulerAngles(2, 1, 0));
    constraint(covarianceSum, meanIn, newPlane.getIteration(), pastPlane.getIteration());
}

constraint::~constraint(){}

float constraint::getPathlessMahalanobisSqr() {
    Eigen::LLT<Eigen::Matrix<float, 6, 6>> llt(covariance);
    return mean.dot(llt.solve(mean));
}

Eigen::Matrix<float, 6, 6> constraint::getCovariance() {
    return covariance;
}
Eigen::Vector<float, 6> constraint::getMean() {
    return mean;
}
int constraint::getNewIteration() {
    return newIteration;
}
int constraint::getPastIteration() {
    return pastIteration;
}