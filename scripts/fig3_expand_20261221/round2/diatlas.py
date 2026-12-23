"""DIATLAS cross-atlas retrieval. Sample before any feature extraction."""
from prepare import *
import pandas as pd
df=pd.read_csv(r/'diatoms.csv')
nt=pd.crosstab(df.official_taxon,df.source)
taxa=nt[(nt>=8).sum(axis=1)>=6]
assert len(taxa)==16
sources=sorted(taxa.columns[(taxa>=8).any(axis=0)].tolist())
rng=np.random.default_rng(20261221)
items=[]; seen=set();manifest=[]
with zipfile.ZipFile(r/'diatoms.zip') as z:
    for label,row in taxa.iterrows():
        for source in row[row>=8].index:
            paths=sorted(df.path[(df.official_taxon==label)&(df.source==source)])
            n=0
            for j in rng.permutation(len(paths)):
                key=paths[j].lstrip('/')
                with Image.open(io.BytesIO(z.read(key))) as im:
                    rgba=im.convert('RGBA')
                    white=Image.new('RGB',im.size,'white')
                    white.paste(rgba,mask=rgba.getchannel('A'))
                    patch=scale(np.asarray(white))
                dig=hashlib.sha256(patch).hexdigest()
                if dig in seen:continue
                seen.add(dig)
                items.append((key,patch,label,source,sources.index(source)))
                manifest.append((key,label,source,sources.index(source),dig))
                n+=1
                if n==8:break
            assert n==8,(label,source,n)
assert len(items)==768
pd.DataFrame(manifest,columns=['path','official_taxon','source','fold','sha256']).to_csv(X/'diatlas_manifest.csv',index=False)
save('diatlas','ret',items,-len(sources))
