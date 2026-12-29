import trial as q,sys,os,json
q.T.optim.AdamW([q.T.zeros(1,requires_grad=True)],fused=True)
for i,(k,seed,m) in enumerate(sum([json.load(open('order.json'))[p] for p in sys.argv[2:]],[])):
 if 'ABCDEF'.index(k)!=int(sys.argv[1]):continue
 if os.fork()==0:
  q.run(k,seed,m)
  os._exit(0)
 assert os.wait()[1]==0
