"""Exhaustive short-mask check against optimal interval cardinality."""
from disjoint import pack


def main():
    tested = 0
    for gap in range(2,8):
        optimum = [0]*4096
        for mask in range(1,4096):
            optimum[mask] = max(optimum[mask>>1],(mask&1)+optimum[mask>>gap])
            for latest in (False,True):
                bits = pack(mask,gap,latest)
                assert bits & ~mask==0 and bits.bit_count()==optimum[mask]
                assert all(not bits & (bits>>s) for s in range(1,gap))
                tested += 1
    print(tested,'masks checked')


if __name__=='__main__':
    main()
