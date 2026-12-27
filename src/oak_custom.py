"""Single-class YOLOv8n, static 640 ONNX, OAK inference, host NMS with CAM_A."""
import argparse,time
from pathlib import Path
import depthai as dai
import cv2
import numpy as np
from types import SimpleNamespace

def decode(output,conf):
    rows=np.asarray(output,dtype=np.float32).reshape(5,8400).T
    rows=rows[np.isfinite(rows).all(axis=1) & (rows[:,4]>=conf) & (rows[:,4]<=1) & (rows[:,2]>0) & (rows[:,3]>0)]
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
    nn=p.create(dai.node.NeuralNetwork)
    nn.setBlobPath(str(Path(__file__).resolve().with_name("survivor6.blob")))
    nn.setNumInferenceThreads(1)
    nn.input.setQueueSize(1)
    nn.input.setBlocking(False)
    cam.preview.link(nn.input)
    out=p.create(dai.node.XLinkOut)
    out.setStreamName("nn")
    nn.out.link(out.input)
    stream=nn.passthrough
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
    import csv
    p=argparse.ArgumentParser()
    p.add_argument('--conf',type=float,default=.35)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if not 0<args.conf<1: p.error('Use a threshold between 0 and 1')
    pipe=build(False,args.conf)
    if args.check:
        print('Pipeline built offline. Camera not tested.')
        return
    dest=Path(__file__).resolve().parent/'runs'/str(time.time_ns())
    dest.mkdir(parents=True)
    print('Custom YOLOv8n on OAK | Q quit | S save | CSV in',dest)
    with dai.Device(pipe) as dev, (dest/'detections.csv').open('w',newline='') as log:
        writer=csv.writer(log)
        writer.writerow(['device_seconds','frame','people','confidence','x_px','y_px','left','top','right','bottom'])
        rgb=dev.getOutputQueue('rgb',3,True)
        nn=dev.getOutputQueue('nn',3,True)
        start=time.monotonic()
        fps=0
        count=0
        while True:
            a,b=rgb.get(),nn.get()
            if a.getSequenceNum()!=b.getSequenceNum():
                raise RuntimeError('Unsynchronised frames. Reconnect and retry.')
            raw=a.getCvFrame()
            frame=raw.copy()
            det=decode(b.getLayerFp16('output0'),args.conf)
            prefix=[a.getTimestampDevice().total_seconds(),a.getSequenceNum(),len(det)]
            if not det: writer.writerow(prefix+['']*7)
            for d in det:
                x,y,r,t=[min(639,max(0,int(v*640))) for v in (d.xmin,d.ymin,d.xmax,d.ymax)]
                writer.writerow(prefix+[round(d.confidence,4),(x+r)//2,(y+t)//2,x,y,r,t])
            labels=draw(frame,det)
            count+=1
            now=time.monotonic()
            if now-start>=1:
                fps=count/(now-start)
                print(f'{fps:.1f} FPS', ' | '.join(labels) or 'No person')
                log.flush()
                start,count=now,0
            cv2.putText(frame,f'OAK custom   {fps:.1f} FPS   People: {len(det)}',(8,24),0,.6,(0,255,255),2)
            cv2.imshow('AirMouse | CAM_A | Custom onboard',frame)
            k=cv2.waitKey(1)&255
            if k in (27,113):break
            if k==115:
                for name,img in [('raw',raw),('marked',frame)]:
                    print(name,cv2.imwrite(str(dest/f'{prefix[1]}_{name}.jpg'),img))
    cv2.destroyAllWindows()
if __name__=='__main__':main()
