"""Single-class YOLOv8n, static 640 ONNX, laptop CPU with CAM_A."""
import argparse,time
from pathlib import Path
import depthai as dai
import cv2
import numpy as np
from types import SimpleNamespace

def detect(net,frame,conf):
    net.setInput(cv2.dnn.blobFromImage(frame,1/255,(640,640),swapRB=True))
    rows=net.forward()[0].T
    boxes=[]
    scores=[]
    for row in rows[rows[:,4]>=conf]:
        if row[4:].argmax()!=0: continue
        x,y,w,h=map(float,row[:4])
        boxes.append([x-w/2,y-h/2,w,h])
        scores.append(float(row[4]))
    out=[]
    for i in np.asarray(cv2.dnn.NMSBoxes(boxes,scores,conf,.45)).flatten():
        x,y,w,h=boxes[i]
        out.append(SimpleNamespace(label=0,confidence=scores[i],xmin=x/640,ymin=y/640,xmax=(x+w)/640,ymax=(y+h)/640))
    return out

def model():
    path=Path(__file__).resolve().with_name("best.onnx")
    if not path.exists():
        raise SystemExit(f"Put your exported model here: {path}")
    print("Testing",path)
    net=cv2.dnn.readNetFromONNX(str(path))
    net.setInput(np.zeros((1,3,640,640),np.float32))
    shape=net.forward().shape
    if shape!=(1,5,8400):
        raise SystemExit(f"Expected one-class YOLOv8n output (1,5,8400), got {shape}. Export with nms=False.")
    print("Custom model loaded on laptop CPU")
    return net

def build(preview, confidence):
    p = dai.Pipeline()
    cam = p.create(dai.node.ColorCamera)
    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setPreviewSize(640,640)
    cam.setPreviewKeepAspectRatio(True)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(8)
    stream = cam.preview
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
    cpu = not args.preview
    net = model() if cpu else None
    pipeline = build(True,args.conf)
    if args.check:
        print("Pipeline built. No hardware test performed.")
        return
    print("Connecting to OAK. Press Q to quit or S to save a raw and marked image.")
    with dai.Device(pipeline) as dev:
        print("USB", dev.getUsbSpeed())
        rgb = dev.getOutputQueue("rgb",1,False)
        start = time.monotonic()
        count,fps = 0,0.
        while True:
            packet = rgb.get()
            boxes = []
            raw = packet.getCvFrame()
            if cpu: boxes = detect(net,raw,args.conf)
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
            cv2.imshow("AirMouse | Custom CPU | CAM_A | 640 x 640",frame)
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
