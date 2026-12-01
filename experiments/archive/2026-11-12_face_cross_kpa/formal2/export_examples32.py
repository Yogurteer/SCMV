"""Fixed first 32 generation targets, no selection by attack outcome."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;out=R/'deliverables/final';z=np.load(R/'generation_eval/evaluator_only/truths.npz')
for part in range(4):
    sheet=Image.new('RGB',(960,8*215+40),'white');d=ImageDraw.Draw(sheet)
    for j,s in enumerate(['target image','P0 no-search control','E4 attack','oracle target vector']):d.text((j*240+10,12),s,fill='black')
    for k,i in enumerate(range(part*8,part*8+8)):
        tid=int(z['target_ids'][i]);paths=[R/str(z['image_path'][i])]+[R/'generation_eval/generate'/g/f'target_{tid:05d}.png' for g in ['no_leak','e3','oracle']]
        for j,p in enumerate(paths):
            im=Image.open(p).convert('RGB');im.thumbnail((210,185));sheet.paste(im,(j*240+(240-im.width)//2,35+k*215+(185-im.height)//2));d.text((j*240+10,222+k*215),f'target record {tid}',fill='black')
    sheet.save(out/f'fixed_targets_{part*8+1:02d}_{part*8+8:02d}.png')
print('32_FIXED_EXAMPLES_EXPORTED',flush=True)
