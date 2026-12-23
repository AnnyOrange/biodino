from more import *
def go():
 z=zipfile.ZipFile(r/'Cervical Cell Image Database.zip')
 strat('herlev',[(k,scale(read((z,k))),k.split('/')[0]) for k in sorted(z.namelist()) if k.lower().endswith('.bmp')],'ret')
 bg=zipdata('BBBC006_v1_images_z_16.zip')
 rows=list(csv.reader((r/'BBBC006_v1_counts.csv').open()))[1:]
 def key(s):return s.split('_w1')[0]
 table={key(k):k for k in bg if '_w1' in k}
 assert len(table)==len(rows)==768
 save('bbbc006','reg',[(key(k),scale(read(bg[table[key(k)]])),float(n),well,-1) for n,k,site,well,*_ in rows],5)
 bg=zipdata('BBBC028_images.zip')
 strat('bbbc028',[(k,scale(read(bg[k])),k.split('-')[0]) for k in sorted(bg)],'ret')
if __name__=='__main__':go()
