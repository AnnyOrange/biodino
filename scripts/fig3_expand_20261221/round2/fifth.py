from more import *
def fifth():
 z=zipfile.ZipFile(r/'anemia_data.zip')
 a=[(k,scale(read((z,k))),k.split('/')[1]) for k in sorted(z.namelist()) if '/images/' in k and k.endswith('.tif')]
 strat('redtell',a,'ret')
if __name__=='__main__':fifth()
