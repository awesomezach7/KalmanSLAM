#include <support/serial_write.h>

static void imuIntegrator(Eigen::Vector3d accOffset, Eigen::Vector3d accVari, Eigen::Vector3d gyroOffset, Eigen::Vector3d gyroVari) {
  unsigned long startTime = micros();
  unsigned long elapsedTimeMicros;
  double elapsedTimeSeconds;
  unsigned long lastUpdate = millis();
  
  Eigen::Vector3d velocity(0.0, 0.0, 0.0);
  
  for(;;) {
    vTaskDelay(watchdog_delay);
    digitalWrite(LED_BUILTIN, (millis() / 1000) % 2);
    
    elapsedTimeMicros = micros() - startTime;
    elapsedTimeSeconds = double(elapsedTimeMicros) / 1000000.0;
    startTime = micros();

    if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
      serial_write("imuIntegrator failed to access i2cMutex within 100ms");
    } else {
      int32_t gyro[3];
      AccGyr.Get_G_Axes(gyro);
      xSemaphoreGive(i2cMutex);
      Eigen::Vector3d gyroscope = {static_cast<double>(gyro[0]), static_cast<double>(gyro[1]), static_cast<double>(gyro[2])};
      gyroscope += gyroOffset;
      double radConvert = elapsedTimeSeconds * (0.001) * (PI/180.0);
      Eigen::Vector3d dAngleHalf = gyroscope * radConvert * (0.5);
      if (xSemaphoreTake(locationsMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        serial_write("imuIntegrator failed to access locationsMutex within 100ms");
      } else {
        Orientation *= Eigen::Quaterniond(cos(dAngleHalf.norm()), sin(dAngleHalf[0]), 
                                          sin(dAngleHalf[1]), sin(dAngleHalf[2]));
        Orientation.normalize();
        xSemaphoreGive(locationsMutex);
      }
    }

    if (USE_ACCELEROMETER) {
      if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        serial_write("imuIntegrator failed to access i2cMutex within 100ms");
      } else {
        int32_t acc[3];
        AccGyr.Get_X_Axes(acc);
        xSemaphoreGive(i2cMutex);
        Eigen::Vector3d accelerometer = {static_cast<double>(acc[0]), static_cast<double>(acc[1]), static_cast<double>(acc[2])};
        accelerometer = (accelerometer + accOffset) * gravAccel/1000;
        if (xSemaphoreTake(locationsMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
          serial_write("imuIntegrator failed to access locationsMutex in 100ms");
        } else {
          Eigen::Vector3d trueAccel(Orientation * accelerometer);
          trueAccel[2] -= gravAccel;
          velocity += trueAccel * elapsedTimeSeconds;
          position += velocity * elapsedTimeSeconds;
          xSemaphoreGive(locationsMutex);
        }
      }
    }
    if (millis() - lastUpdate > 20) {
      if (xSemaphoreTake(locationsMutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        serial_write("imuIntegrator failed to access locationsMutex in 100ms");
      } else {
        std::vector<float> inertialUpdateData = {
          static_cast<float>(Orientation.w()), static_cast<float>(Orientation.x()), static_cast<float>(Orientation.y()), static_cast<float>(Orientation.z()),
          static_cast<float>(position[0]), static_cast<float>(position[1]), static_cast<float>(position[2]),
          static_cast<float>(velocity[0]), static_cast<float>(velocity[1]), static_cast<float>(velocity[2]),
          static_cast<float>(elapsedTimeSeconds * 1000.0)
        };
        xSemaphoreGive(locationsMutex);
        lastUpdate = millis();
        serial_write("inertialUpdate: ", inertialUpdateData);
      }
    }
  }
}

#include <tasks/surfaceMatcher.h>

#include <tasks/aligner.h>

#define CALIBRATION_SECONDS 3.0
#define gravMilliGs 1000.0
static void imuCalibrator(void * pvParameters) {
  unsigned long calibratorStartTime = micros();
  int n = 0;
  Eigen::Vector3d accMean = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyroMean = Eigen::Vector3d::Zero();
  Eigen::Vector3d accM2 = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyroM2 = Eigen::Vector3d::Zero();
  while((micros() - calibratorStartTime)/1000000.0 < CALIBRATION_SECONDS) {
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
    16384,
    NULL,
    3,
    &matchTask,
    1
  );
  if (DO_ALIGN) {
    xTaskCreatePinnedToCore(
        aligner,
        "Core0Task",
        32768,
        NULL,
        3,
        &Core0Task,
        0
    );
    }
  xTaskCreatePinnedToCore(
    SerialLogger,
    "SerialLog",
    2048,
    NULL,
    2,
    &SerialLog,
    1
  );
  return imuIntegrator(accOffset, accVari, gyroOffset, gyroVari);
}