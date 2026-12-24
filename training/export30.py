"""Export to GGUF and check the tensor inventory, tokenizer and context size."""
import gguf, numpy as np
from medium30 import Model,torch,sp,D,V,C,L,M,H,Path,sys
folder,target=map(Path,sys.argv[1:3])
model=Model()
model.load_state_dict(torch.load(folder/'aligned.pt',weights_only=True,map_location='cpu'))
tok=sp.SentencePieceProcessor(model_file=str(folder/'vocab.model'))
assert tok.vocab_size()==V
w=gguf.GGUFWriter(target,'llama')
w.add_name('Fadhips Medium '+(sys.argv[3] if len(sys.argv)>3 else '3.0'))
w.add_file_type(1)
w.add_context_length(C)
w.add_embedding_length(D)
w.add_block_count(L)
w.add_feed_forward_length(M)
w.add_head_count(H)
w.add_head_count_kv(H)
w.add_rope_dimension_count(D//H)
w.add_rope_freq_base(10000.)
w.add_layer_norm_rms_eps(1e-5)
w.add_tokenizer_model('llama')
w.add_token_list([tok.id_to_piece(i) for i in range(V)])
w.add_token_types([2 if i==0 else 3 if i in (1,2) else 6 if tok.is_byte(i) else 1 for i in range(V)])
w.add_token_scores([tok.get_score(i) for i in range(V)])
w.add_bos_token_id(1)
w.add_eos_token_id(2)
w.add_unk_token_id(0)
w.add_add_bos_token(True)
for k,p in model.state_dict().items():
    a=p.numpy()
    assert np.isfinite(a).all()
    w.add_tensor(k,a.astype(np.float16 if a.ndim==2 else np.float32))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
r=gguf.GGUFReader(target)
assert sum(t.n_elements for t in r.tensors)==26745216
assert len(r.fields['tokenizer.ggml.tokens'].data)==V
print('GGUF OK',target.stat().st_size)
with torch.no_grad():
    for q in ['halo','apa itu ram','siapa kamu','buat kode python halo']:
        x=torch.tensor([[1]+tok.encode('Tanya: '+q+'\nJawab:')])
        print(q,model(x,[-1]).argmax(-1).item())
