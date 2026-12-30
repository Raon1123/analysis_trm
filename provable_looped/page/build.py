"""Fill the page template with the published weights and the current status."""
import json, os
d = os.path.dirname(os.path.abspath(__file__)); r = lambda p: open(os.path.join(d, p)).read()
w = json.dumps(json.loads(r('../weights/weights.json'))); s = json.dumps(json.loads(r('status.json')), ensure_ascii=False).replace('</', '<\\/')
os.makedirs(os.path.join(d, 'dist_page'), exist_ok=True)
open(os.path.join(d, 'dist_page/index.html'), 'w').write(r('index.html').replace('/*WEIGHTS*/', w).replace('/*STATUS*/', s))
