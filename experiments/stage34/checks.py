from router import *
data=read()
audit(data,range(34101,34106))
rows=[r for g in data.values() for r in g.values()]
print(len(rows),sum(x['steps'] for x in rows),sum(x['tokens'] for x in rows),sum(len(x['saved_bytes']) for x in rows))
print('max grad',max(x['grad_rel'] for x in rows))
print('max NLL',max(abs(r['nll']-g['e'+str(r['batch'])]['nll']) for g in data.values() for r in g.values()))
