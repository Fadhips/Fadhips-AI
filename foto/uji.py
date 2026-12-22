"""Tes kecil tanpa inferensi mahal. Jalankan setelah pemasangan dengan python uji.py."""
from foto import references,prepare
import io,base64
from PIL import Image

def pic(size,color):
    buf=io.BytesIO()
    Image.new('RGB',size,color).save(buf,format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

if __name__=='__main__':
    entry=pic((200,200),'black')
    images,checks=references([entry,entry,pic((400,400),'white')])
    assert len(images)==2
    assert checks[0]['warnings']==['resolusi kecil','sangat gelap']
    assert 'duplikat diabaikan' in checks[1]['warnings']
    assert 'sangat terang' in checks[2]['warnings']
    for invalid in ({'prompt':''},{'size':'1024x1024'},{'prompt':'nsfw'},{'strength':1},{'references':[entry]*6},{'references':['abc']},{'seed':-1}):
        try:prepare({'prompt':'a car',**invalid})
        except ValueError:pass
        else:raise AssertionError(invalid.keys())
    print('Pemeriksaan gambar, parameter dan batas masukan lulus.')
