import random
import math
from functools import cmp_to_key


class Node(object):
    def __init__(self, plaintext=None, ciphertext=None, height=None):
        self.plaintext = plaintext
        self.ciphertext = ciphertext
        self.lchild = None
        self.rchild = None
        self.height = height
        self.lchild_num = 0
        self.rchild_num = 0



def ore_comp(u, v):
    if u == v:
        return 0
    L = len(u)
    cnt = 0
    min_len = min(len(u), len(v))
    while cnt < min_len and u[cnt] == v[cnt]:
        cnt += 1
    if cnt == len(u) or cnt == len(v):
        return 1 if len(u) > len(v) else -1

    if (int(u[cnt]) + 1) % 3 == int(v[cnt]):
        return -1
    else:
        return 1


class Tree(object):
    def __init__(self, min_range=0, max_range=2 ** 32):
        self.root = None
        self.min_range = min_range
        self.max_range = max_range

    def _get_all_plaintexts(self, node, plaintexts):
        if node:
            self._get_all_plaintexts(node.lchild, plaintexts)
            plaintexts.append(node.plaintext)
            self._get_all_plaintexts(node.rchild, plaintexts)

    def _build_balanced_tree(self, sorted_plaintexts, min_cipher, max_cipher, height):

        if not sorted_plaintexts:
            return None
        mid_idx = len(sorted_plaintexts) // 2
        mid_plaintext = sorted_plaintexts[mid_idx]
        mid_cipher = min_cipher + math.ceil((max_cipher - min_cipher) / 2)

        node = Node(mid_plaintext, mid_cipher, height)

        left_list = sorted_plaintexts[:mid_idx]
        node.lchild = self._build_balanced_tree(left_list, min_cipher, mid_cipher, height + 1)
        node.lchild_num = len(left_list)

        right_list = sorted_plaintexts[mid_idx + 1:]
        node.rchild = self._build_balanced_tree(right_list, mid_cipher, max_cipher, height + 1)
        node.rchild_num = len(right_list)

        return node

    def rebalance(self, new_x):
        plaintexts = []
        self._get_all_plaintexts(self.root, plaintexts)

        exists = False
        for p in plaintexts:
            if ore_comp(p, new_x) == 0:
                exists = True
                break

        if not exists:
            plaintexts.append(new_x)

        plaintexts.sort(key=cmp_to_key(ore_comp))

        self.root = self._build_balanced_tree(plaintexts, self.min_range, self.max_range, 0)

        return self._find_node(self.root, new_x)

    def _find_node(self, node, x):
        """在新树中查找特定明文的节点"""
        while node:
            res = ore_comp(node.plaintext, x)
            if res == 0:
                return node, node.ciphertext
            elif res == 1:
                node = node.lchild
            else:
                node = node.rchild
        return None, None

    def get_ciphertext(self, plaintext):
        """获取给定明文的最终密文"""
        _, ct = self._find_node(self.root, plaintext)
        return ct

    def batch_add(self, plaintexts, pre_value=None, post_value=None):
        """批量添加明文列表，构建平衡树"""
        if pre_value is None:
            pre_value = self.min_range
        if post_value is None:
            post_value = self.max_range
        unique_plaintexts = list(set(plaintexts))
        unique_sorted = sorted(unique_plaintexts, key=cmp_to_key(ore_comp))
        self.root = self._build_balanced_tree(unique_sorted, pre_value, post_value, 0)

    def add(self, x, pre_value=None, post_value=None):
        if pre_value is None: pre_value = self.min_range
        if post_value is None: post_value = self.max_range

        if self.root is None:
            cipher = pre_value + math.ceil((post_value - pre_value) / 2)
            node = Node(x, cipher, 0)
            self.root = node
            return node, node.ciphertext

        current_node = self.root

        while True:
            comp_result = ore_comp(current_node.plaintext, x)
            if comp_result == 0:
                return current_node, current_node.ciphertext
            if comp_result == 1:
                post_value = current_node.ciphertext
                if post_value - pre_value < 2:
                    return self.rebalance(x)

                current_node.lchild_num += 1
                if current_node.lchild is None:
                    new_cipher = pre_value + math.ceil((post_value - pre_value) / 2)
                    node = Node(x, new_cipher, current_node.height + 1)
                    current_node.lchild = node
                    return node, node.ciphertext
                else:
                    current_node = current_node.lchild
            else:
                pre_value = current_node.ciphertext
                if post_value - pre_value < 2:
                    return self.rebalance(x)

                current_node.rchild_num += 1
                if current_node.rchild is None:
                    new_cipher = pre_value + math.ceil((post_value - pre_value) / 2)
                    node = Node(x, new_cipher, current_node.height + 1)
                    current_node.rchild = node
                    return node, node.ciphertext
                else:
                    current_node = current_node.rchild

    def in_order(self, node, plaintexts, ciphertexts, tree_height):
        if node:
            self.in_order(node.lchild, plaintexts, ciphertexts, tree_height)
            plaintexts.append(node.plaintext)
            ciphertexts.append(node.ciphertext)
            tree_height[0] = max(tree_height[0], node.height + 1)
            self.in_order(node.rchild, plaintexts, ciphertexts, tree_height)


def encrypt(encrypt_tree, dataset, min_value, max_value):
    if len(dataset) == 0:
        return None
    encrypt_tree.batch_add(dataset, min_value, max_value)
    cts = [encrypt_tree.get_ciphertext(i) for i in dataset]
    return cts




def tree_regulation(encrypt_tree, dataset, min_value, max_value):
    cts = encrypt(encrypt_tree, dataset, min_value, max_value)
    return cts

