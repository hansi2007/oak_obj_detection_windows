"""Read CAM_A factory calibration for the 640x640 centre-cropped preview."""
import json
from pathlib import Path
import depthai as dai

with dai.Device() as device:
    cal = device.readCalibration()
    sock = dai.CameraBoardSocket.CAM_A
    K = cal.getCameraIntrinsics(sock, 1920, 1080)   # the 1080p video frame
    scale, crop_x = 640 / 1080, (1920 - 1080) / 2    # centre square, then resize
    K640 = [[K[0][0]*scale, 0, (K[0][2]-crop_x)*scale],
            [0, K[1][1]*scale, K[1][2]*scale],
            [0, 0, 1]]
    data = {"device_id": device.getMxId(), "socket": "CAM_A",
            "width": 640, "height": 640,
            "fx": K640[0][0], "fy": K640[1][1], "cx": K640[0][2], "cy": K640[1][2],
            "K": K640,
            "distortion": list(cal.getDistortionCoefficients(sock)),
            "distortion_model": str(cal.getDistortionModel(sock)),
            "lens_position": cal.getLensPosition(sock),
            "validated_against_measurement": False}

Path("config").mkdir(exist_ok=True)
Path("config/camera_calibration.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data, indent=2))
