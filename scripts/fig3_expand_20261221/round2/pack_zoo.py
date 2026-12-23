from more import *
def zoo():
 z=zipfile.ZipFile(r/'ZooID_HierarchicalDataset.zip')
 a=[]
 for k in sorted(z.namelist()):
  if k.startswith('ZooID_HierarchicalDataset/Phylum') and k.lower().endswith(('.jpg','.tif','.jpeg')):
   with Image.open(io.BytesIO(z.read(k))) as im:
    try:a.append((k,scale(np.array(im.convert('RGB'))),k.split('/')[1]))
    except OSError as exc:print('decode failed',k,exc,flush=True)
 assert len(a)>=590
 strat('zooid',a,'ret')
def co():
 bg=zipdata('BBBC026_v1_images.zip')
 a=[]
 for k in sorted(bg):
  well=k.split('_')[1];label=well[1:]
  if label in ['01','23']:
   a.append((k,scale(read(bg[k])),int(label=='23'),well[0],-1))
 assert len(a)==144
 save('bbbc026','cls',a,4)
if __name__=='__main__':
 for job in sys.argv[1:]:globals()[job]()
