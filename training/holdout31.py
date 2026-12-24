"""Separate prompts for final comparison. No sampling, tools, web, or assistant."""
import eval31
cases=[
 ('arti','eh, jelaskan dong kegunaan RAM',r'ram.*sementara'),
 ('arti','aku mau tahu apa itu SSD',r'ssd.*flash'),
 ('arti','pengertian dari GPU apa',r'gpu.*prosesor'),
 ('arti','jelasin sebentar apa itu CSS',r'css.*tampilan'),
 ('arti','minta penjelasan tentang CPU',r'cpu.*prosesor'),
 ('arti','boleh terangkan makna database',r'database.*data'),
 ('arti','kalau Python itu apa ya',r'python.*bahasa pemrograman'),
 ('arti','apa sih pengertian JSON',r'json.*data'),
 ('arti','tolong jelaskan ke saya apa itu AI',r'ai.*kecerdasan buatan'),
 ('arti','coba ceritakan tentang git',r'git.*(perubahan|versi)'),
 ('sosial','hei halo fadhips','fadhips|halo'),
 ('sosial','kamu ini siapa ya','fadhips'),
 ('sosial','makasih banyak ya kak','sama.sama'),
 ('sosial','hallo, gimana kabar kamu','siap|baik'),
 ('kode','bikinin fungsi tambah pakai python',r'def tambah.*return a *\+ *b'),
 ('kode','tuliskan program python cetak halo',r"""^print\(["']Halo["']\)$"""),
 ('kode','buat contoh hello world python',r"""^print\(["']Hello,? [Ww]orld!?["']\)$"""),
 ('kode','tolong bikin judul halo pakai html','<h1>halo</h1>'),
]
if __name__=='__main__':
    from bahasa31 import selected
    samples={eval31.key(q) for _,q,_ in selected(True)}
    assert not [q for _,q,_ in cases if eval31.key(q) in samples]
    eval31.run(cases)
