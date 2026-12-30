"""Check suffix and saturated successor state against literal substring search."""
import random
from shift_match import ShiftMatch


def reference(prompt,history,limit):
    for size in range(limit,1,-1):
        candidates = []
        for end in range(size,len(prompt)):
            if prompt[end-size:end]==history[-size:]:
                token = prompt[end]
                count = dict(candidates).get(token,0)
                candidates = [(token,min(3,count+1))]+[(t,c) for t,c in candidates if t!=token][:1]
        if candidates:
            (a,n),(b,m) = (candidates+[(-1,0)])[:2]
            return a,n,b,m
    return -1,0,-1,0


def main():
    rng = random.Random(250)
    checks = 0
    for alphabet in (1,2,4,16,2048):
        for _ in range(6):
            prompt = [rng.randrange(alphabet) for _ in range(64)]
            suffix = prompt[5:21]+[rng.randrange(alphabet) for _ in range(16)]
            for limit in (2,3,4,6,8,16,32):
                state = ShiftMatch(prompt,limit)
                history = prompt[1:]
                for token in suffix:
                    assert state.pair()==reference(prompt[1:],history,limit)
                    checks += 1
                    state.advance(token)
                    history.append(token)
    print(checks,'queries matched')


if __name__=='__main__':
    main()
