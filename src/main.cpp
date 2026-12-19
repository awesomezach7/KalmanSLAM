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

// INITIALIZATION CODE

TaskHandle_t Core0Task;
TaskHandle_t matchTask;
TaskHandle_t Core1Task;
TaskHandle_t SerialLog;

#include <tasks/imu.h>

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