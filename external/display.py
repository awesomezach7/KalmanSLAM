import time
from pathlib import Path

import numpy as np
import viser
import serial
import serial.tools.list_ports
import viser.transforms as tf
import trimesh
from collections import deque

import struct

Accumulate = False
showPlanes = True
step_through = False
breadboardScale = 2

ports = serial.tools.list_ports.comports()
for port in ports:
    if port.device == "/dev/ttyACM0" or port.device == "/dev/ttyACM1" or port.device == "/dev/ttyACM2":
        SerialPort = serial.Serial(port=port.device, baudrate = 115200)
SerialPort.flushInput()
SerialPort.flushOutput()
time.sleep(1)

def cov_to_transform(cov: np.ndarray, n_std: float = 1.0):
    # Eigendecomposition of symmetric covariance matrix
    eigvals, eigvecs = np.linalg.eigh(cov)
    
    # Ensure a proper right-handed rotation matrix (det = +1)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] = -eigvecs[:, 0]
        
    scales = n_std * np.sqrt(np.maximum(eigvals, 1e-8))
    wxyz = tf.SO3.from_matrix(eigvecs).wxyz
    return scales, wxyz

def step(inputQueue, breadboard):
    cloudUpdated = False
    while cloudUpdated == False:
        identifier = inputQueue.popleft()
        if identifier == 1:
            poseData = inputQueue.popleft()
            print("Quaternion = ", poseData[0])
            print("Position = ", poseData[1])
            print("Velocity = ", poseData[2])
            breadboard.wxyz = poseData[0]
            breadboard.position = poseData[1]
        else:
            inputQueue.popleft()
            print("identifier failure")
    
def main():
    START_MARKER = 0x7E
    END_MARKER = 0x7F
    ESCAPE_BYTE = 0x7D
    END_LINE = 0x0A
    in_packet = False
    descriptorString = ""
    floatBytes = []
    server = viser.ViserServer()
    mesh = trimesh.load_mesh(str(Path(__file__).parent / "breadboard.obj"))
    assert isinstance(mesh, trimesh.Trimesh)
    mesh.apply_scale(0.001 * breadboardScale)
    inputQueue = deque()
    breadboard = server.scene.add_mesh_simple(
        "/Breadboard",
        vertices = mesh.vertices,
        faces = mesh.faces,
        wxyz = tf.SO3.from_quaternion_xyzw(xyzw = np.array([0.0, 0.0, 0.0, 1.0])).wxyz,
        position = (0, 0, 0)
    )
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    #sphere.visual.vertex_colors = [240, 140, 40, 255]
    material = trimesh.visual.material.PBRMaterial(
    baseColorFactor=[240 / 255, 140 / 255, 40 / 255, 40 / 255],
    alphaMode="BLEND",
)
    sphere.visual = trimesh.visual.TextureVisuals(material=material)
    covs = server.scene.add_batched_meshes_trimesh(
        "/covs",
        mesh=sphere,
        batched_scales=np.ndarray((0, 3)),
        batched_wxyzs=np.ndarray((0, 4)),
        batched_positions=np.ndarray((0, 3)),
    )
    cloud = server.scene.add_point_cloud(
        "/RecentCloud",
        points = np.ndarray((0, 3)),
        colors = (218, 165, 32),
        point_size = 0.02
    )
    constraints = server.scene.add_arrows(
        "/constraints",
        points = np.ndarray((0, 2, 3)),
        colors = (44, 146, 184),
        shaft_radius = 0.02,
        head_radius = 0.05,
        head_length = 0.1
    )
    
    print("Open your browser to http://localhost:8080")
    print("Press Ctrl+C to exit")
    if (step_through):
        button = server.gui.add_button(label="Step", color="indigo")
        button.on_click(lambda _:(step(inputQueue, breadboard)))
    while True:
        try:
            Input = SerialPort.read(1)[0]
        except serial.serialutil.SerialException:
            while True:
                time.sleep(1) # Pause indefinately if serial port is unplugged
        if not in_packet:
            if Input == START_MARKER:
                in_packet = True
            elif Input == END_LINE:
                # convert floatBytes list to float list
                if (len(floatBytes) % 4 == 0 and len(floatBytes) != 0) :
                    num_floats = len(floatBytes) // 4
                    floats = struct.unpack(f'{num_floats}f', bytes(floatBytes))
                    if descriptorString.strip() == "planeUpdate:":
                        try:
                            mean = np.array([floats[0], floats[1], floats[2]])
                            cov = np.array([[floats[3], floats[4], floats[5]], [floats[6], floats[7], floats[8]], [floats[9], floats[10], floats[11]]])
                            scales, wxyz = cov_to_transform(cov, n_std=1.5)
                            if (showPlanes) :
                                covs.batched_scales = np.append(covs.batched_scales, scales)
                                covs.batched_wxyzs = np.append(covs.batched_wxyzs, wxyz)
                                covs.batched_positions = np.append(covs.batched_positions, mean)
                            #covs = server.scene.add_batched_meshes_trimesh(
                            #    "/covs",
                            #    mesh=sphere,
                            #    scale=tuple(scales),
                            #    wxyz=wxyz,
                            #    position=mean,
                            #)

                        except ValueError, IndexError:
                            print("exception")
                            SerialPort.flushInput()
                            SerialPort.flushOutput()
                    elif descriptorString.strip() == "recentCloud:":
                        try:
                            if (not Accumulate):
                                cloud.points = np.ndarray((0,3))
                            for i in range(0, (len(floats)//3)-1):
                                cloud.points = np.vstack([cloud.points, [[floats[3*i], floats[3*i+1], floats[3*i+2]]]])
                        except ValueError, IndexError:
                            print("exception")
                            SerialPort.flushInput()
                            SerialPort.flushOutput()
                    elif descriptorString.strip() == "inertialUpdate:":
                        try:
                            if step_through:
                                breadboardWxyz = tf.SO3.from_quaternion_xyzw(xyzw = np.array([floats[1], floats[2], floats[3], floats[0]])).wxyz
                                breadboardPosition = (floats[4], floats[5], floats[6])
                                breadboardVelocity = (floats[7], floats[8], floats[9])
                                inputQueue.append(1)
                                inputQueue.append([breadboardWxyz, breadboardPosition, breadboardVelocity])
                            else:
                                breadboard.wxyz = tf.SO3.from_quaternion_xyzw(xyzw = np.array([floats[1], floats[2], floats[3], floats[0]])).wxyz
                                breadboard.position = (floats[4], floats[5], floats[6])
                        except ValueError, IndexError:
                            SerialPort.flushInput()
                            SerialPort.flushOutput()
                    elif descriptorString.strip() == "constraintLine:":
                        try:
                            line = np.array([[floats[0], floats[1], floats[2]], [floats[3], floats[4], floats[5]]])
                            constraints.points = np.append(constraints.points, line)
                        except ValueError, IndexError:
                            print("exception")
                            SerialPort.flushInput()
                            SerialPort.flushOutput()
                descriptorString = ""
                floatBytes = []
            else:
                descriptorString += chr(Input)
        else:
            if Input == END_MARKER:
                in_packet = False
            else:
                if Input == ESCAPE_BYTE:
                    Input = SerialPort.read(1)[0] ^ 0x20
                floatBytes.append(Input)

if __name__=="__main__":
    main()