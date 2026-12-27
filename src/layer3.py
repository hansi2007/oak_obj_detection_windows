"""Put beside quick.py and airmouse_yolov8n.blob. Stop all other OAK clients."""
import json,sys
from pathlib import Path
import depthai as dai
import quick

def calibration(device):
    c=device.readCalibration()
    socket=dai.CameraBoardSocket.CAM_A
    return dict(socket='CAM_A',width=640,height=640,
                K=c.getCameraIntrinsics(socket,640,640,keepAspectRatio=True),
                distortion=c.getDistortionCoefficients(socket),
                note='Factory estimate for center crop. Validate on the actual preview before projection. Mount transform not included.')

def pixels(d):
    return [float(max(0,min(639,int(640*v)))) for v in (d.xmin,d.ymin,d.xmax,d.ymax)]

def run():
    if '--ros' not in sys.argv:
        with dai.Device() as device:
            data=calibration(device)
        path=Path('cam_a_640.json')
        path.write_text(json.dumps(data,indent=2))
        print(path.resolve(),data['K'])
        return
    import rclpy
    import rclpy.duration
    from sensor_msgs.msg import Image
    from roxx_interfaces.msg import SurvivorDetection
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node=rclpy.create_node('layer3_oak_rgb')
    pub=node.create_publisher(SurvivorDetection,'/roxx/survivors/detections',10)
    rgb=node.create_publisher(Image,'/oakd/rgb/image_raw',qos_profile_sensor_data)
    try:
        with dai.Device(quick.build(False,0.35)) as dev:
            images=dev.getOutputQueue('rgb',4,True)
            boxes=dev.getOutputQueue('det',4,True)
            while rclpy.ok():
                frame,det=images.get(),boxes.get()
                while frame.getSequenceNum()!=det.getSequenceNum():
                    if frame.getSequenceNum()<det.getSequenceNum(): frame=images.get()
                    else: det=boxes.get()
                msg=Image()
                msg.header.frame_id='oak_rgb_camera_optical_frame'
                age=(dai.Clock.now()-frame.getTimestamp()).total_seconds()
                msg.header.stamp=(node.get_clock().now()-rclpy.duration.Duration(seconds=age)).to_msg()
                img=frame.getCvFrame()
                msg.height,msg.width=img.shape[:2]
                msg.encoding='bgr8'
                msg.step=msg.width*3
                msg.data=img.tobytes()
                rgb.publish(msg)
                for d in det.detections:
                    if d.label!=0: continue
                    out=SurvivorDetection()
                    out.header=msg.header
                    out.class_name='person'
                    out.confidence=float(d.confidence)
                    out.track_id=0
                    out.depth_m=0.0
                    out.bbox_x_min,out.bbox_y_min,out.bbox_x_max,out.bbox_y_max=pixels(d)
                    pub.publish(out)
                rclpy.spin_once(node,timeout_sec=0)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
if __name__=='__main__': run()
