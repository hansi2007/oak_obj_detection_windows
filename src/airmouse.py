"""OAK-D Lite, Python 3.11, DepthAI 2.32. Run with --preview or --check for diagnostics."""
import argparse, hashlib, time, urllib.request
from pathlib import Path
import depthai as dai
import cv2

URL = "https://raw.githubusercontent.com/ikramaliokz/Yolov8-OAK-D-ForDepth/3dfd597895113557681354484b7e628561d91351/models/yolov8n_openvino_2022.1_6shave.blob"
SHA = "551595c7bbb1880aa50617689446e96dd905aad20abb2243ca828248ddad753a"
BLOB = Path(__file__).resolve().with_name("airmouse_yolov8n.blob")

def model():
    if not BLOB.exists():
        print("Downloading community YOLOv8n (6.4 MB) from GitHub...")
        with urllib.request.urlopen(URL, timeout=35) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise SystemExit("Download failed integrity check. Check your connection.")
        BLOB.write_bytes(data)
    if hashlib.sha256(BLOB.read_bytes()).hexdigest() != SHA:
        raise SystemExit(f"Unexpected model hash. Move {BLOB} aside and retry.")
    return dai.OpenVINO.Blob(str(BLOB))

def build(preview, confidence):
    p = dai.Pipeline()
    cam = p.create(dai.node.ColorCamera)
    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setPreviewSize(640,640)
    cam.setPreviewKeepAspectRatio(True)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(15)
    stream = cam.preview
    if not preview:
        nn = p.create(dai.node.YoloDetectionNetwork)
        nn.setBlob(model())
        nn.setNumClasses(80)
        nn.setCoordinateSize(4)
        nn.setAnchors([])
        nn.setAnchorMasks({})
        nn.setConfidenceThreshold(confidence)
        nn.setIouThreshold(0.45)
        nn.setNumInferenceThreads(2)
        nn.input.setBlocking(False)
        cam.preview.link(nn.input)
        stream = nn.passthrough
        out = p.create(dai.node.XLinkOut)
        out.setStreamName("det")
        nn.out.link(out.input)
    rgb = p.create(dai.node.XLinkOut)
    rgb.setStreamName("rgb")
    stream.link(rgb.input)
    return p

def draw(frame, detections):
    h,w = frame.shape[:2]
    points = []
    for d in detections:
        if d.label != 0:
            continue
        x,y,r,b = [min(n-1,max(0,int(v*n))) for v,n in
                   zip((d.xmin,d.ymin,d.xmax,d.ymax),(w,h,w,h))]
        u,v = (x+r)//2,(y+b)//2
        label = f"Person {d.confidence:.0%}  X={u} Y={v}"
        points.append(label)
        cv2.rectangle(frame,(x,y),(r,b),(0,255,100),2)
        cv2.circle(frame,(u,v),5,(0,0,255),-1)
        pos = (min(x,w-270),max(47,y-7))
        for color,t in [((0,0,0),4),((255,255,255),1)]:
            cv2.putText(frame,label,pos,0,0.54,color,t,cv2.LINE_AA)
    return points

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--conf",type=float,default=0.35)
    args = parser.parse_args()
    pipeline = build(args.preview,args.conf)
    if args.check:
        print("Pipeline built. No hardware test performed.")
        return
    print("Connecting to OAK. Press Q to quit or S to save a raw and marked image.")
    with dai.Device(pipeline) as dev:
        print("USB", dev.getUsbSpeed())
        rgb = dev.getOutputQueue("rgb",4,True)
        det = None if args.preview else dev.getOutputQueue("det",4,True)
        start = time.monotonic()
        count,fps = 0,0.
        while True:
            packet = rgb.get()
            boxes = []
            if det is not None:
                result = det.get()
                while packet.getSequenceNum() != result.getSequenceNum():
                    if packet.getSequenceNum() < result.getSequenceNum():
                        packet = rgb.get()
                    else:
                        result = det.get()
                boxes = result.detections
            raw = packet.getCvFrame()
            frame = raw.copy()
            points = draw(frame,boxes)
            count += 1
            now = time.monotonic()
            if now-start >= 1:
                fps = count/(now-start)
                start,count = now,0
                print(f"{fps:.1f} FPS", " | ".join(points) or ("Preview" if args.preview else "No person"))
            status = "Preview" if args.preview else f"People in frame: {len(points)}"
            cv2.putText(frame,f"{status}   {fps:.1f} FPS",(7,22),0,.58,(0,255,255),2)
            cv2.imshow("AirMouse | CAM_A | 640 x 640",frame)
            key = cv2.waitKey(1) & 255
            if key in (27,ord('q')): break
            if key == ord('s'):
                stamp = str(time.time_ns())
                for kind,img in [('raw',raw),('marked',frame)]:
                    path = Path.cwd()/f"{stamp}_{kind}.jpg"
                    print("Saved" if cv2.imwrite(str(path),img) else "Write failed",path)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
