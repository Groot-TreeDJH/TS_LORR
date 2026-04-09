import math
import hashlib
import random
import threading
import time
from string import ascii_uppercase, digits
from collections import Counter
from functools import cmp_to_key

class EncodeORE:
    def __init__(self, k, l1, l2):
        self.k = self.K_gen(k)
        self.l1 = l1
        self.l2 = l2
        self.cache = {}
    def sort_order(self, x):
        sorted_indices = sorted(range(len(x)), key=lambda i: x[i])
        ranks = [0] * len(x)
        for rank, idx in enumerate(sorted_indices):
            ranks[idx] = rank
        return ranks

    def K_gen(self, n):
        return ''.join(random.choice(ascii_uppercase + digits) for _ in range(n))

    def prf(self, msg):
        LEN = self.l1 + self.l2
        pad = "0" * (LEN - len(str(msg)))
        data = (str(msg) + pad + str(self.k)).encode()
        return int(hashlib.sha224(data).hexdigest(), 16)

    def float_to_fixed_bin(self, m, V, l):
        if not (1 <= V < 10):
            print(m)
            raise ValueError("V must satisfy 1 <= V < 10")

        int_part = int(V)
        frac_part = V - int_part

        int_bin = format(int_part, '04b')

        frac_len = l - 4
        frac_bin = ''
        f = frac_part
        for _ in range(frac_len):
            f *= 2
            if f >= 1:
                frac_bin += '1'
                f -= 1
            else:
                frac_bin += '0'

        return int_bin + frac_bin

    def encode_ore_scientific(self, ms):
        Bs = []
        for m in ms:
            if m == 0:
                raise ValueError("m must be a positive integer")
            E = int(math.floor(math.log10(m)))
            V = m / (10 ** E)
            if V >= 10:
                V = V / 10
                E += 1

            E_bin = bin(E)[2:]
            V_bin = self.float_to_fixed_bin(m, V, self.l1)

            if len(V_bin) < self.l1:
                V_bin = V_bin + '0' * (self.l1 - len(V_bin))
            else:
                V_bin = V_bin[:self.l1]

            if len(E_bin) < self.l2:
                E_bin = '0' * (self.l2 - len(E_bin)) + E_bin
            else:
                E_bin = E_bin[:self.l2]

            B = E_bin + V_bin
            if 'b' in B:
                raise ValueError(f"非法字符 'b' 出现在编码结果中: m={m}, B={B}")
            Bs.append(B)
        return Bs

    def Enc(self, ms):
        res = []
        for m in ms:
            if m in self.cache:
                res.append(self.cache[m])
                continue

            tmp_m = ""
            tmpres = ""
            for i in m:
                tmp_m += i
                try:
                    last_digit = int(tmp_m[-1])
                except ValueError:
                    print(f"ValueError: 无法将字符 '{tmp_m[-1]}' 转换为整数，字符串为 tmp_m={tmp_m}，完整串为 m={m}")
                    last_digit = 0

                val = (self.prf(tmp_m[:-1]) + last_digit) % 3
                tmpres += str(val)

            self.cache[m] = tmpres
            res.append(tmpres)

        return res

    def ore_comp(self, u, v):
        if u == v:
            return 0
        L = len(u)
        cnt = 0
        while u[cnt] == v[cnt]:
            cnt += 1
        if (int(u[cnt]) + 1) % 3 == int(v[cnt]):
            return -1
        else:
            return 1

    def frequency_enc(self, str_list):
        counts = Counter(str_list)
        return [counts[x] for x in str_list]

    def int_comp(self, u, v):
        if u == v:
            return 0
        elif u > v:
            return 1
        else:
            return -1

    def verify_mapping(self, A, B):
        n = len(A)
        for i in range(n):
            for j in range(n):
                if A[i] < A[j] and not (B[i] <= B[j]):
                    return False
                if A[i] > A[j] and not (B[i] >= B[j]):
                    return False
        return True


    def ore_sort_ranks(self, ct):
        n = len(ct)
        indexed = list(enumerate(ct))

        def cmp(a, b):
            i, u = a
            j, v = b
            res = self.ore_comp(u, v)
            if res != 0:
                return res
            return i - j
        sorted_indexed = sorted(indexed,
                                key=cmp_to_key(cmp))
        ranks = [0] * n
        for rank, (orig_idx, _) in enumerate(sorted_indexed):
            ranks[orig_idx] = rank

        return ranks
    def encode_encryption_ORE(self, ms):
        min_val = min(ms)
        if min_val <= 0:
            offset = -min_val + 2
            ms_shifted = [m + offset for m in ms]
        else:
            ms_shifted = [m + 1 for m in ms]
        Bs = self.encode_ore_scientific(ms_shifted)
        return self.Enc(Bs)

