"""Fadhips Foto • Powered by Stability AI. No remote inference."""
import os,io,math,base64,hashlib,secrets,re
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
from PIL import Image,ImageOps,ImageStat
import numpy as np
from unduh import MODEL,meta,valid
Image.MAX_IMAGE_PIXELS=25_000_000
ROOT=Path(__file__).resolve().parent
pipe=None

def load():
    global pipe
    if pipe is None:
        for filename,check in meta['files'].items():
            if not valid(MODEL/filename,*check):
                raise RuntimeError('Bobot tidak lengkap. Jalankan unduh.py untuk memeriksa model.')
        import torch
        from diffusers import StableDiffusionPipeline
        torch.set_num_threads(min(4,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else 2))
        model=StableDiffusionPipeline.from_pretrained(str(MODEL),local_files_only=True,variant='fp16',
               torch_dtype=torch.float16,use_safetensors=True,low_cpu_mem_usage=True)
        model.vae.enable_tiling()
        model.set_progress_bar_config(disable=True)
        pipe=model
    return pipe

def references(values):
    if not isinstance(values,list) or len(values)>5:raise ValueError('Batas lima referensi.')
    seen=set()
    refs=[];report=[]
    for n,src in enumerate(values):
        if not isinstance(src,str) or len(src)>9_000_000:raise ValueError('Ukuran referensi terlalu besar.')
        try:
            raw=base64.b64decode(src.split(',',1)[-1],validate=True)
            if len(raw)>6000000:raise ValueError()
            with Image.open(io.BytesIO(raw),formats=['PNG','JPEG','WEBP']) as im:
                if im.width*im.height>25000000:raise ValueError()
                w,h=im.size
                im.draft('RGB',(1024,1024))
                im.thumbnail((1024,1024))
                img=ImageOps.exif_transpose(im).convert('RGB')
        except Exception as exc:raise ValueError(f'Periksa gambar {n+1}. Gunakan JPEG, PNG atau WebP hingga 6 MB dan 25 megapiksel.') from exc
        fp=hashlib.sha256(img.tobytes()).digest()
        flags=[]
        if min(w,h)<384:flags.append('resolusi kecil')
        mean=ImageStat.Stat(img.convert('L')).mean[0]
        if mean<40 or mean>220:flags.append('sangat gelap' if mean<40 else 'sangat terang')
        if fp in seen:flags.append('duplikat diabaikan')
        else:
            seen.add(fp);refs.append(img)
        report.append(dict(number=n+1,width=w,height=h,warnings=flags))
    return refs,report

def prepare(data):
    if not isinstance(data,dict) or data.get('model','fadhips-foto')!='fadhips-foto':
        raise ValueError('Gunakan model fadhips-foto.')
    prompt=data.get('prompt')
    if not isinstance(prompt,str) or not 1<=len(prompt.strip())<=400:raise ValueError('Tulis prompt 1–400 karakter.')
    if re.search(r'\b(nsfw|nude|nudity|naked|telanjang|bugil|topless|porn\w*|erotic|seks\w*|sex\w*|lingerie|fetish|gore|horor|horror|xxx|explicit|undress)\b|tanpa (pakaian|busana)',prompt,re.I):
        raise ValueError('Studio foto mendukung konten umum dan potret berpakaian lengkap.')
    size=data.get('size','512x512')
    if size not in ['384x384','512x512']:raise ValueError('Pilih 384x384 atau 512x512.')
    seed=data.get('seed',secrets.randbits(32))
    if type(seed)!=int or not 0<=seed<2**32:raise ValueError('Seed harus 0 sampai 4294967295.')
    strength=data.get('strength',.5)
    if type(strength) not in (float,int) or strength not in [.25,.5,.75]:raise ValueError('Gunakan strength 0.25, 0.5, atau 0.75.')
    refs,report=references(data.get('references',[]))
    return prompt.strip(),int(size[:3]),seed,strength,refs,report

def generate(data):
    prompt,size,seed,strength,refs,report=prepare(data)
    model=load()
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline
    with torch.inference_mode():
        generator=torch.Generator(device='cpu').manual_seed(seed)
        args=dict(prompt='Realistic photograph, '+prompt+', natural light, fine detail, fully clothed if people are present',generator=generator,guidance_scale=0.0)
        if refs:
            img2img=StableDiffusionImg2ImgPipeline(**model.components)
            img2img.set_progress_bar_config(disable=True)
            result=img2img(image=ImageOps.fit(refs[0],(size,size)),strength=strength,num_inference_steps=4,**args)
        else:
            result=model(width=size,height=size,num_inference_steps=2,**args)
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:raise ValueError('Hasil diblokir.')
        im=result.images[0]
    if len(refs)>1:
        # Blend channel statistics only. No face data is extracted.
        pixels=np.asarray(im,dtype=np.float32)
        colors=np.concatenate([np.asarray(ref.resize((64,64)),dtype=np.float32).reshape(-1,3) for ref in refs[1:]])
        mean=pixels.mean((0,1))
        scale=np.clip(colors.std(0)/np.maximum(pixels.std((0,1)),1),.7,1.35)
        matched=(pixels-mean)*scale+colors.mean(0)
        im=Image.fromarray((pixels*.65+matched*.35).clip(0,255).astype('uint8'))
    if max(ImageStat.Stat(im).stddev)<1:raise RuntimeError('Hasil kosong. Coba seed lain atau periksa kompatibilitas CPU.')
    output=io.BytesIO()
    im.save(output,format='PNG')
    return dict(seed=seed,model='fadhips-foto',size=f'{size}x{size}',references=report,
                data=[dict(b64_json=base64.b64encode(output.getvalue()).decode('ascii'))])
