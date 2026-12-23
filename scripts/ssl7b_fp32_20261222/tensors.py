import sys,zipfile,pickletools,collections
for path in sys.argv[1:]:
 with zipfile.ZipFile(path) as z:
  data=z.read(next(f for f in z.namelist() if f.endswith('/data.pkl')))
  print(path,sorted(set(value for op,value,_ in pickletools.genops(data) if op.name=='GLOBAL' and 'Storage' in value)))
