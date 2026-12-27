"""Run from the quick.py folder. Builds an offline gallery and logs new onboard results."""
from pathlib import Path
import sys, os, time, csv, base64, html
from datetime import datetime
root=Path.cwd()
sys.path.insert(0,str(root))
def gallery():
    photos={p.name:p for d in [root/'dataset'/'marked',root] for p in d.glob('*_marked.jpg')}
    if not photos:
        print('No marked photos yet. Press S in the demo.')
        return
    report=root/'AirMouse_demo.html'
    with report.open('w',encoding='utf8') as f:
        f.write("""<!doctype html><meta charset=utf-8><title>AirMouse | Person detection</title>
<style>body{background:#102333;color:white;font:16px system-ui;margin:4%}h1{color:#79ecd8}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:24px}figure{margin:0}img{width:100%;border-radius:10px}figcaption{font-size:13px;color:#abcbdc}</style>
<h1>AirMouse &nbsp; / &nbsp; Person detection</h1>OAK-D Lite &middot; Center RGB camera &middot; Pretrained YOLOv8n
<p>X and Y mark the box center in the 640 &times; 640 image, measured in pixels from the top left. Confidence is the model score. Repeated sightings may show the same person.</p>""")
        f.write(f'<h2>{len(photos)} saved frames</h2><main>')
        for name,p in sorted(photos.items(),reverse=True):
            f.write('<figure><img loading="lazy" src="data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()+'"><figcaption>'+html.escape(name)+'</figcaption></figure>')
        f.write('</main>')
    print(report)
    if os.name=='nt': os.startfile(str(report))

def live():
    import quick
    old=quick.draw
    path=root/f'detections_{time.time_ns()}.csv'
    print('Recording new frames to',path)
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['laptop_time','frame','people_in_frame','box_number','confidence','x_px','y_px'])
        frame=0
        def draw(img,boxes):
            nonlocal frame
            frame+=1
            boxes=[d for d in boxes if d.label==0]
            stamp=datetime.now().isoformat(timespec='milliseconds')
            h,w=img.shape[:2]
            def center(a,b,n):
                return sum(min(n-1,max(0,int(v*n))) for v in (a,b))//2
            if not boxes: writer.writerow([stamp,frame,0,'','','',''])
            for i,d in enumerate(boxes,1):
                writer.writerow([stamp,frame,len(boxes),i,round(d.confidence,4),center(d.xmin,d.xmax,w),center(d.ymin,d.ymax,h)])
            f.flush()
            return old(img,boxes)
        quick.draw=draw
        sys.argv=['quick.py','--onboard']
        quick.main()
if __name__=='__main__':
    if '--live' in sys.argv: live()
    gallery()
