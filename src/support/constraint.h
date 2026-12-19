#include <ArduinoEigen.h>

class constraint {
    public:
        constraint(Eigen::Matrix<float, 6, 6> covarianceIn, Eigen::Vector<float, 6> meanIn, int newIterationIn, int pastIterationIn);
        ~constraint();
    private:
        Eigen::Matrix<float, 6, 6> covariance;
        Eigen::Vector<float, 6> mean;
        int newIteration;
        int pastIteration;
};

constraint::constraint(Eigen::Matrix<float, 6, 6> covarianceIn, Eigen::Vector<float, 6> meanIn, int newIterationIn, int pastIterationIn){
    covariance = covarianceIn;
    mean = meanIn;
    newIteration = newIterationIn;
    pastIteration = pastIterationIn;
}

constraint::~constraint(){}