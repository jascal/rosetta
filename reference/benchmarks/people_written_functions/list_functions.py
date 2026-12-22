"""The 250 list functions of BIG-bench `list_functions` (google/BIG-bench, Apache-2.0), translated literally.

FUNCTIONS: id -> source text. raw(name, list) -> list: the function itself. apply(name, s): on arrays [n, 8] of 0..9.
"""
from collections import Counter
from math import prod
from itertools import accumulate, pairwise

import numpy as np


FUNCTIONS = {
    'c001': 'remove all but element 3',
    'c002': 'remove all but element 3',
    'c003': 'remove all but element 7',
    'c004': 'remove all but element 7',
    'c005': 'remove all but element N + 1, N = element 1',
    'c006': 'the first 2 elements',
    'c007': 'remove all but the first 2 elements',
    'c008': 'the first 6 elements',
    'c009': 'remove all but the first 6 elements',
    'c010': 'elements 2 through N + 1, N = element 1',
    'c011': 'elements 2 through 4',
    'c012': 'remove all but elements 2 through 4',
    'c013': 'elements 3 through 7',
    'c014': 'remove all but elements 3 through 7',
    'c015': 'elements M + 2 through N + 2, M = element 1, N = element 2',
    'c016': 'replace element 2 with an 8',
    'c017': 'replace element 2 with an 8 if there is an element 2',
    'c018': 'replace element 6 with a 3',
    'c019': 'replace element 6 with a 3 if there is an element 6',
    'c020': 'replace the first element with the last element',
    'c021': 'insert an 8 as element 2',
    'c022': 'insert a 5 as element 2',
    'c023': 'insert as element 2: 8 if the list length > 5 else 5',
    'c024': 'insert as element 2: 8 if element 1 > 5 else 5',
    'c025': 'remove element 2',
    'c026': 'remove element 3',
    'c027': 'remove element 2 if element 1 = element 2, else remove element 3',
    'c028': 'remove element 2 if element 1 > element 2, else remove element 3',
    'c029': 'remove the first two elements',
    'c030': 'remove the last two elements',
    'c031': 'remove whichever are equal: the two elements or the last two',
    'c032': 'remove two elements: the first two if element 1 > last element, else the last two',
    'c033': 'swap elements 1 and 4',
    'c034': 'swap elements 2 and 3',
    'c035': 'swap elements 1 and 4 if element 2 = element 3, else swap elements 2 and 3',
    'c036': 'swap elements 2 and 3 if element 2 > element 3, else swap elements 1 and 4',
    'c037': 'append 3',
    'c038': 'append 9',
    'c039': 'append 3 if the list length is 3, else append 9 if the list length is 9',
    'c040': 'append 3 if the list contains a 3, else append 9 if the list contains a 9',
    'c041': 'the list [9]',
    'c042': 'the list [5, 2]',
    'c043': 'the list [8, 2, 7, 0, 3]',
    'c044': 'the list [1, 9, 4, 3, 2, 5, 8, 0, 4, 9]',
    'c045': 'the input',
    'c046': 'prepend 7',
    'c047': 'concatenate [9, 6, 3, 8, 5] and input',
    'c048': 'remove all but element 1',
    'c049': 'remove element 1',
    'c050': 'prepend element 1',
    'c051': 'prepend element 1 five times',
    'c052': 'repeat element 1 ten times',
    'c053': 'replace element 2 with element 1',
    'c054': 'replace elements 1 and 2 with element 3',
    'c055': 'swap elements 1 and 3 and elements 2 and 4',
    'c056': 'remove element 5',
    'c057': 'insert a 4 as element 7',
    'c058': 'remove the first 7 elements',
    'c059': 'swap elements 4 and 8',
    'c060': 'elements 3, 2, 1, the number 4, then elements 5 and 7, in that order',
    'c061': 'remove all but the last element',
    'c062': 'remove the last element',
    'c063': 'remove the first N + 1 elements, N = element 1',
    'c064': 'remove the first and last elements',
    'c065': 'prepend 9 and append 7',
    'c066': 'left-rotate by 1',
    'c067': 'swap the first and last elements',
    'c068': 'concatenate input and [7, 3, 8, 4, 3]',
    'c069': 'concatenate [9, 3, 4, 0], input, and [7, 2, 9, 1]',
    'c070': 'concatenate input with itself',
    'c071': 'add 2 to every element',
    'c072': 'repeat every element 2 times in order of appearance',
    'c073': 'add the index to every element',
    'c074': 'remove every element whose value < 8',
    'c075': 'remove every element with an even index',
    'c076': 'the maximum, last element, length, first element, and minimum, in that order',
    'c077': 'input length',
    'c078': 'maximum element',
    'c079': 'sum of elements',
    'c080': 'elements in reverse order',
    'c081': 'remove all but element 3',
    'c082': 'remove all but element 3',
    'c083': 'remove all but element 7',
    'c084': 'remove all but element 7',
    'c085': 'remove all but element N + 1, N = element 1',
    'c086': 'swap elements 1 and 4',
    'c087': 'swap elements 2 and 3',
    'c088': 'swap elements 1 and 4 if element 2 = element 3, else swap elements 2 and 3',
    'c089': 'swap elements 2 and 3 if element 2 > element 3, else swap elements 1 and 4',
    'c090': 'the list [18, 42, 77, 20, 36]',
    'c091': 'the list [81, 99, 41, 23, 22, 75, 68, 30, 24, 69]',
    'c092': 'concatenate [92, 63, 34, 18, 55] with input',
    'c093': 'repeat element 1 ten times',
    'c094': 'swap elements 1 and 3 and elements 2 and 4',
    'c095': 'remove the first and last elements',
    'c096': 'prepend 98 and append 37',
    'c097': 'concatenate [11, 21, 43, 19], input, and [7, 89, 0, 57]',
    'c098': 'add the index to every element',
    'c099': 'remove all elements whose value < 50',
    'c100': 'reversed input',
    'c101': 'the list [11,19, 24, 33, 42, 5, 82, 0, 64, 9]',
    'c102': 'the input',
    'c103': 'input length',
    'c104': 'maximum element',
    'c105': 'concatenate all but the last element with all but the first element',
    'c106': 'elements in ascending order',
    'c107': 'unique elements',
    'c108': 'sum of elements',
    'c109': 'product of elements',
    'c110': 'three largest elements in ascending order',
    'c111': 'repeat the largest element N times, where N is the smallest element',
    'c112': 'count from 1 to the last element',
    'c113': 'keep only elements whose ones digit is greater than element 1',
    'c114': 'prepend the last element',
    'c115': 'the unique elements, prepended and appended by their sum',
    'c116': 'reflect the input on itself',
    'c117': 'left-rotate by three elements',
    'c118': 'left-rotate by N elements, N = last element',
    'c119': 'prepend or append 8, if necessary, so the list begins and ends with 8',
    'c120': 'remove all but first element',
    'c121': 'remove all but last element',
    'c122': 'remove all but penultimate element',
    'c123': 'remove all but element N, N = last element',
    'c124': 'element M, M = element N, N = element 1',
    'c125': 'keep only elements whose tens digit equals the tens digit of element 1',
    'c126': 'remove element 1',
    'c127': 'remove last element',
    'c128': 'elements in ascending order after removing elements 1, 2, and 5',
    'c129': 'elements M + 2 through N + 2, M = element 1, N = element 2',
    'c130': 'elements 2 through N + 1, N = element 1',
    'c131': 'keep only elements whose tens digit is even',
    'c132': 'remove element 3',
    'c133': 'remove elements 2 through 5',
    'c134': 'remove elements M through N, M = element 1, N = element 2',
    'c135': 'remove the first 7',
    'c136': 'remove the first occurrence of the largest element',
    'c137': 'remove all occurrences of 3',
    'c138': 'remove all occurrences of element 1',
    'c139': 'remove all occurrences of the smallest and largest elements',
    'c140': 'replace element 2 with a 9',
    'c141': 'replace element M + 2 with N, M = element 1, N = element 2; remove elements 1 and 2',
    'c142': 'every digit in order of appearance',
    'c143': 'replace every occurrence of the largest element with the smallest element',
    'c144': 'replace every occurrence of the largest or smallest element with their absolute difference',
    'c145': 'replace every element with element 1',
    'c146': 'absolute difference of each consecutive pair, in order of appearance',
    'c147': 'each element, followed by its original index',
    'c148': 'count from 1 to each original element, in order of appearance',
    'c149': 'replace each element, M, with M * element 1; remove element 1',
    'c150': 'count from element 1 up to each element, in order of appearance',
    'c151': 'repeat each element, M, M times, in order of appearance',
    'c152': 'replace each element with the product of its digits',
    'c153': 'each unique element followed by its number of occurrences, in order of appearance',
    'c154': 'triple each even element',
    'c155': 'multiply each element by its index',
    'c156': 'reverse the input and add each element to its new index',
    'c157': 'each element followed by 0 if even or 1 if odd, in order of appearance',
    'c158': 'replace each element with 1 if element N equals N, else 0',
    'c159': 'element N counts the number of occurrences of N, up to the largest element',
    'c160': 'replace each element, M, with 99 - M',
    'c161': 'replace each element, M, with M + the input length - M’s index',
    'c162': 'replace each element, M, with 3 * M + 7',
    'c163': 'replace each element, M, with 2 * M - 10',
    'c164': 'replace each element, M, with M / 4 + 5',
    'c165': 'reverse the input and keep only even elements',
    'c166': 'unique elements in ascending order by the sum of their digits',
    'c167': 'keep only elements divisible by 3',
    'c168': 'count from 1 to 10, skipping the input’s length',
    'c169': 'second largest element',
    'c170': 'remove all but element 1 and last element',
    'c171': 'cumulative sum of elements',
    'c172': 'cumulative product of elements',
    'c173': 'replace element N with the largest element in elements 1 through N',
    'c174': 'keep the first N elements, where N is the number of unique elements',
    'c175': 'keep only elements larger than any preceding element',
    'c176': 'sums of each consecutive pair of elements, in order of appearance',
    'c177': 'interleave the input and the reversed input',
    'c178': 'keep only elements followed by an even number',
    'c179': 'take the largest element, append the second largest, prepend the third largest, append the fourth largest, and so on',
    'c180': 'take the smallest element, append the second smallest, prepend the third smallest, append the fourth smallest, and so on',
    'c181': 'reverse the order of elements with even indices',
    'c182': 'keep every third element',
    'c183': 'list the index minus 1 of elements 2 and following equal to element 1',
    'c184': 'keep only odd elements with an even index',
    'c185': 'replace the sublist between the first and last elements with its sum',
    'c186': 'keep only elements greater than element 1',
    'c187': 'concatenate input with itself, separated by 0',
    'c188': 'replace each element with 1 if it is divisible by 3, else 0',
    'c189': 'count from the smallest element to the largest element',
    'c190': 'count by 2 from the first element to the last element',
    'c191': 'repeat each element N times, where N is its tens digit, in order of appearance',
    'c192': 'replace each element, M, with its tens digit',
    'c193': 'input in ascending order, minus an occurrence of both the smallest and largest elements',
    'c194': 'reverse the input; prepend and append the input’s length',
    'c195': 'element 1, followed by 23, 68, 42, 99, 71, followed by last element',
    'c196': 'concatenate [17, 38, 82], input, and [1, 55, 27]',
    'c197': 'replace each element with the number of occurrences of that element',
    'c198': 'unique elements in descending order',
    'c199': 'elements in ascending order, each preceded by its rank',
    'c200': 'tens digits of the elements in ascending order',
    'c201': 'elements > element 1, followed by elements < element 1',
    'c202': 'the indices of every even number',
    'c203': 'the first M positive multiples of the smallest element, where M is the input’s length',
    'c204': 'keep only elements followed by 0',
    'c205': 'product of elements divisible by 4',
    'c206': 'keep only elements whose value is between the first two elements',
    'c207': 'element-wise sum of the input and the reversed input',
    'c208': 'keep only the last N elements, where N is the last element',
    'c209': 'elements in ascending order; insert sum of smallest and largest elements at index 3',
    'c210': 'unique elements with last element inserted at index M, where M is element 1',
    'c211': 'reverse input; insert elements 4 and 5 so they are fourth and third from last, respectively',
    'c212': 'insert 3 at index 3, 3 times',
    'c213': 'three smallest elements in ascending order',
    'c214': 'remove elements 1 and N+1, where N is element 1',
    'c215': 'replace element M + 1 with the length of the input, M = element 1; drop element 1',
    'c216': 'elements in ascending order by tens digits',
    'c217': 'elements in ascending order by ones digits',
    'c218': 'keep only elements 2 and following equal to element 1',
    'c219': 'keep only every other element, starting from the end of the list',
    'c220': 'if input length is even, double each element, else triple it',
    'c221': 'sum of even elements',
    'c222': 'replace each element with the input length',
    'c223': 'swap the digits of each element',
    'c224': 'the last element, followed by element 1, followed by the second to last element, followed by element 2, and so on',
    'c225': 'remove first and last two elements',
    'c226': 'remove first M and last N elements, M = element 1, N = last element',
    'c227': 'interleave input and reversed input; keep only unique elements in order of appearance',
    'c228': 'replace each element with the number of occurrences of that element so far in the input',
    'c229': 'keep only first N elements of the reversed input, N = element 1',
    'c230': 'count by 2 from the smallest element to the largest element',
    'c231': 'the number of occurrences of each unique element in ascending order',
    'c232': 'mean value of the input',
    'c233': 'number of occurrences of each unique element, in order of appearance',
    'c234': 'repetitions in order of first appearance',
    'c235': 'count up and down between elements',
    'c236': 'even elements divided by 2',
    'c237': 'cumulative sum of unique elements',
    'c238': 'keep only elements that appear exactly once',
    'c239': 'number of repetitions in the input',
    'c240': 'number of elements equal to the input length',
    'c241': 'number of even elements',
    'c242': 'take the largest unique element, append the second largest unique element, prepend the third largest unique element, append the fourth largest unique element, and so on',
    'c243': 'number of odd elements',
    'c244': 'number of 3s',
    'c245': 'number of times element 1 appears in elements 2 and following',
    'c246': 'number of unique elements',
    'c247': 'elements before the first 0',
    'c248': 'elements after the last 0',
    'c249': 'use 0s to delimit sublists; give element 1 of each sublist',
    'c250': 'use 0s to delimit sublists; concatenate reverse of each sublist',
}


# ---- helpers (element numbers count from 1, as in the source) ----
def _el(l, i):
    """[element i], or [] when there is no such element."""
    return [l[i - 1]] if 1 <= i <= len(l) else []


def _sub(l, a, b):
    """Elements a through b; empty when a > b."""
    return l[max(a, 1) - 1:max(b, 0)]


def _drop(l, *which):
    return [v for i, v in enumerate(l, 1) if i not in which]


def _put(l, i, v):
    """Replace element i by v; no effect when there is no element i."""
    if 1 <= i <= len(l):
        l = l[:i - 1] + [v] + l[i:]
    return l


def _ins(l, i, *vs):
    """Insert so that the first new value is element i (clamped to the ends)."""
    i = max(i - 1, 0)
    return l[:i] + list(vs) + l[i:]


def _swap(l, *pairs):
    l = list(l)
    for a, b in pairs:
        if a <= len(l) and b <= len(l):
            l[a - 1], l[b - 1] = l[b - 1], l[a - 1]
    return l


def _uniq(l):
    return list(dict.fromkeys(l))


def _without(l, v):
    """l minus the first occurrence of v."""
    if v in l:
        i = l.index(v)
        return l[:i] + l[i + 1:]
    return l


def _rot(l, n):
    n = n % len(l) if l else 0
    return l[n:] + l[:n]


def _up(a, b, step=1):
    return list(range(a, b + 1, step))


def _zig(l):
    """Last element, third from last, ... down to the front, then the skipped elements in order."""
    return l[::-2] + l[len(l) % 2::2]


def _fan(l):
    """Element 1 in the middle, later ones placed alternately outside it; the last one always ends at the right."""
    return _zig(l)[::-1]


def _groups(l):
    out = [[]]
    for v in l:
        if v == 0:
            out.append([])
        else:
            out[-1].append(v)
    return out


def _flat(ls):
    return [v for x in ls for v in x]


def _runs(l):
    out = l[:1]
    for a, b in pairwise(l):
        out += range(a + 1, b + 1) if b >= a else range(a - 1, b - 1, -1)
    return out


def _so_far(l):
    seen, out = {}, []
    for v in l:
        seen[v] = seen.get(v, 0) + 1
        out.append(seen[v])
    return out


def _records(l):
    out = []
    for v in l:
        if not out or v > out[-1]:
            out.append(v)
    return out


def _first_equal_or_last_equal(l):
    if len(l) < 2:
        return l
    head, tail = l[0] == l[1], l[-1] == l[-2]
    gone = ({0, 1} if head else set()) | ({len(l) - 2, len(l) - 1} if tail else set())
    return [v for i, v in enumerate(l) if i not in gone]


def _reverse_even_places(l):
    l = list(l)
    l[1::2] = l[1::2][::-1]
    return l


def _count_each(l, order):
    c = Counter(l)
    return [c[v] for v in order]


def _repeats(l):
    return _flat([v] * (n - 1) for v, n in Counter(l).items())


def _once(l):
    c = Counter(l)
    return [v for v in l if c[v] == 1]


def _spread(l):
    a, b = min(l, default=0), max(l, default=0)
    return [b - a if v in (a, b) else v for v in l]


def _middle_sum(l):
    return l[:1] + [sum(l[1:-1])] + l[-1:] if len(l) > 1 else l


def _wrap8(l):
    l = l if l[:1] == [8] else [8] + l
    return l if l[-1] == 8 else l + [8]


def _pointer(l):
    m = _el(l, l[0]) if l else []
    return _el(l, m[0]) if m else []


# The published examples contradict the text (or need more than it says); the examples were followed.
EXAMPLES_OVER_TEXT = ("c023", "c024", "c113", "c116", "c142", "c152", "c179", "c180", "c224", "c242")
# Not settled by text or examples for some inputs of 8 digits; most literal reading taken.
AMBIGUOUS = ("c031", "c110", "c118", "c134", "c169", "c199", "c210", "c213", "c249")
# Only a missing element or an empty range is unsettled: treated as nothing there.
MISSING_ELEMENT = ("c005", "c015", "c085", "c123", "c124", "c129", "c214", "c215")

RAW = {
1: lambda l: _el(l, 3),
2: lambda l: _el(l, 3),
3: lambda l: _el(l, 7),
4: lambda l: _el(l, 7),
5: lambda l: _el(l, l[0] + 1),
6: lambda l: l[:2],
7: lambda l: l[:2],
8: lambda l: l[:6],
9: lambda l: l[:6],
10: lambda l: _sub(l, 2, l[0] + 1),
11: lambda l: _sub(l, 2, 4),
12: lambda l: _sub(l, 2, 4),
13: lambda l: _sub(l, 3, 7),
14: lambda l: _sub(l, 3, 7),
15: lambda l: _sub(l, l[0] + 2, l[1] + 2),
16: lambda l: _put(l, 2, 8),
17: lambda l: _put(l, 2, 8),
18: lambda l: _put(l, 6, 3),
19: lambda l: _put(l, 6, 3),
20: lambda l: l[-1:] + l[1:],
21: lambda l: _ins(l, 2, 8),
22: lambda l: _ins(l, 2, 5),
23: lambda l: _ins(l, 2, 8 if len(l) < 5 else 5),
24: lambda l: _ins(l, 2, 8 if l[0] < 5 else 5),
25: lambda l: _drop(l, 2),
26: lambda l: _drop(l, 3),
27: lambda l: _drop(l, 2 if l[0] == l[1] else 3),
28: lambda l: _drop(l, 2 if l[0] > l[1] else 3),
29: lambda l: l[2:],
30: lambda l: l[:-2],
31: _first_equal_or_last_equal,
32: lambda l: l[2:] if l[0] > l[-1] else l[:-2],
33: lambda l: _swap(l, (1, 4)),
34: lambda l: _swap(l, (2, 3)),
35: lambda l: _swap(l, (1, 4) if l[1] == l[2] else (2, 3)),
36: lambda l: _swap(l, (2, 3) if l[1] > l[2] else (1, 4)),
37: lambda l: l + [3],
38: lambda l: l + [9],
39: lambda l: l + ([3] if len(l) == 3 else [9] if len(l) == 9 else []),
40: lambda l: l + ([3] if 3 in l else [9] if 9 in l else []),
41: lambda l: [9],
42: lambda l: [5, 2],
43: lambda l: [8, 2, 7, 0, 3],
44: lambda l: [1, 9, 4, 3, 2, 5, 8, 0, 4, 9],
45: lambda l: l,
46: lambda l: [7] + l,
47: lambda l: [9, 6, 3, 8, 5] + l,
48: lambda l: l[:1],
49: lambda l: l[1:],
50: lambda l: l[:1] + l,
51: lambda l: l[:1] * 5 + l,
52: lambda l: l[:1] * 10,
53: lambda l: l[:1] * 2 + l[2:],
54: lambda l: _put(_put(l, 1, l[2]), 2, l[2]),
55: lambda l: l[2:4] + l[:2] + l[4:],
56: lambda l: _drop(l, 5),
57: lambda l: _ins(l, 7, 4),
58: lambda l: l[7:],
59: lambda l: _swap(l, (4, 8)),
60: lambda l: [l[2], l[1], l[0], 4, l[4], l[6]],
61: lambda l: l[-1:],
62: lambda l: l[:-1],
63: lambda l: l[l[0] + 1:],
64: lambda l: l[1:-1],
65: lambda l: [9] + l + [7],
66: lambda l: _rot(l, 1),
67: lambda l: _swap(l, (1, len(l))),
68: lambda l: l + [7, 3, 8, 4, 3],
69: lambda l: [9, 3, 4, 0] + l + [7, 2, 9, 1],
70: lambda l: l + l,
71: lambda l: [v + 2 for v in l],
72: lambda l: [v for v in l for _ in (0, 1)],
73: lambda l: [v + i for i, v in enumerate(l, 1)],
74: lambda l: [v for v in l if v >= 8],
75: lambda l: l[::2],
76: lambda l: [max(l), l[-1], len(l), l[0], min(l)],
77: lambda l: [len(l)],
78: lambda l: [max(l)],
79: lambda l: [sum(l)],
80: lambda l: l[::-1],
81: lambda l: _el(l, 3),
82: lambda l: _el(l, 3),
83: lambda l: _el(l, 7),
84: lambda l: _el(l, 7),
85: lambda l: _el(l, l[0] + 1),
86: lambda l: _swap(l, (1, 4)),
87: lambda l: _swap(l, (2, 3)),
88: lambda l: _swap(l, (1, 4) if l[1] == l[2] else (2, 3)),
89: lambda l: _swap(l, (2, 3) if l[1] > l[2] else (1, 4)),
90: lambda l: [18, 42, 77, 20, 36],
91: lambda l: [81, 99, 41, 23, 22, 75, 68, 30, 24, 69],
92: lambda l: [92, 63, 34, 18, 55] + l,
93: lambda l: l[:1] * 10,
94: lambda l: l[2:4] + l[:2] + l[4:],
95: lambda l: l[1:-1],
96: lambda l: [98] + l + [37],
97: lambda l: [11, 21, 43, 19] + l + [7, 89, 0, 57],
98: lambda l: [v + i for i, v in enumerate(l, 1)],
99: lambda l: [v for v in l if v >= 50],
100: lambda l: l[::-1],
101: lambda l: [11, 19, 24, 33, 42, 5, 82, 0, 64, 9],
102: lambda l: l,
103: lambda l: [len(l)],
104: lambda l: [max(l)],
105: lambda l: l[:-1] + l[1:],
106: sorted,
107: _uniq,
108: lambda l: [sum(l)],
109: lambda l: [prod(l)],
110: lambda l: sorted(l)[-3:],
111: lambda l: [max(l)] * min(l),
112: lambda l: _up(1, l[-1]),
113: lambda l: [v for v in l if v % 10 < l[0]],
114: lambda l: l[-1:] + l,
115: lambda l: [sum(_uniq(l))] + _uniq(l) + [sum(_uniq(l))],
116: lambda l: l[::-1] + l[1:],
117: lambda l: _rot(l, 3),
118: lambda l: _rot(l, l[-1]),
119: _wrap8,
120: lambda l: l[:1],
121: lambda l: l[-1:],
122: lambda l: l[-2:-1],
123: lambda l: _el(l, l[-1]),
124: _pointer,
125: lambda l: [v for v in l if v // 10 == l[0] // 10],
126: lambda l: l[1:],
127: lambda l: l[:-1],
128: lambda l: sorted(_drop(l, 1, 2, 5)),
129: lambda l: _sub(l, l[0] + 2, l[1] + 2),
130: lambda l: _sub(l, 2, l[0] + 1),
131: lambda l: [v for v in l if v // 10 % 2 == 0],
132: lambda l: _drop(l, 3),
133: lambda l: _drop(l, 2, 3, 4, 5),
134: lambda l: [v for i, v in enumerate(l, 1) if not l[0] <= i <= l[1]],
135: lambda l: _without(l, 7),
136: lambda l: _without(l, max(l, default=0)),
137: lambda l: [v for v in l if v != 3],
138: lambda l: [v for v in l if v != l[0]],
139: lambda l: (lambda a, b: [v for v in l if v != a and v != b])(min(l), max(l)),
140: lambda l: _put(l, 2, 9),
141: lambda l: _put(l, l[0] + 2, l[1])[2:],
142: lambda l: [x for v in l for x in (v // 10, v % 10)],
143: lambda l: (lambda a, b: [a if v == b else v for v in l])(min(l), max(l)),
144: _spread,
145: lambda l: l[:1] * len(l),
146: lambda l: [abs(a - b) for a, b in pairwise(l)],
147: lambda l: [x for i, v in enumerate(l, 1) for x in (v, i)],
148: lambda l: [x for v in l for x in range(1, v + 1)],
149: lambda l: [v * l[0] for v in l[1:]],
150: lambda l: [x for v in l for x in (range(l[0], v + 1) if v > l[0] else (v,))],
151: lambda l: [v for v in l for _ in range(v)],
152: lambda l: [(v // 10) * (v % 10) for v in l],
153: lambda l: [x for kv in Counter(l).items() for x in kv],
154: lambda l: [3 * v if v % 2 == 0 else v for v in l],
155: lambda l: [v * i for i, v in enumerate(l, 1)],
156: lambda l: [v + i for i, v in enumerate(l[::-1], 1)],
157: lambda l: [x for v in l for x in (v, v % 2)],
158: lambda l: [int(v == i) for i, v in enumerate(l, 1)],
159: lambda l: [l.count(i) for i in range(1, max(l) + 1)],
160: lambda l: [99 - v for v in l],
161: lambda l: [v + len(l) - i for i, v in enumerate(l, 1)],
162: lambda l: [3 * v + 7 for v in l],
163: lambda l: [2 * v - 10 for v in l],
164: lambda l: [v // 4 + 5 for v in l],
165: lambda l: [v for v in l[::-1] if v % 2 == 0],
166: lambda l: sorted(_uniq(l), key=lambda v: v // 10 + v % 10),
167: lambda l: [v for v in l if v % 3 == 0],
168: lambda l: [i for i in range(1, 11) if i != len(l)],
169: lambda l: sorted(l)[-2:-1],
170: lambda l: l[:1] + l[-1:],
171: lambda l: list(accumulate(l)),
172: lambda l: list(accumulate(l, lambda a, b: a * b)),
173: lambda l: list(accumulate(l, max)),
174: lambda l: l[:len(set(l))],
175: _records,
176: lambda l: [a + b for a, b in pairwise(l)],
177: lambda l: [x for ab in zip(l, l[::-1]) for x in ab],
178: lambda l: [a for a, b in pairwise(l) if b % 2 == 0],
179: lambda l: _fan(sorted(l, reverse=True)),
180: lambda l: _fan(sorted(l)),
181: _reverse_even_places,
182: lambda l: l[2::3],
183: lambda l: [i for i, v in enumerate(l) if i and v == l[0]],
184: lambda l: [v for v in l[1::2] if v % 2],
185: _middle_sum,
186: lambda l: [v for v in l if v > l[0]],
187: lambda l: l + [0] + l,
188: lambda l: [int(v % 3 == 0) for v in l],
189: lambda l: _up(min(l), max(l)),
190: lambda l: _up(l[0], l[-1], 2),
191: lambda l: [v for v in l for _ in range(v // 10)],
192: lambda l: [v // 10 for v in l],
193: lambda l: sorted(l)[1:-1],
194: lambda l: [len(l)] + l[::-1] + [len(l)],
195: lambda l: l[:1] + [23, 68, 42, 99, 71] + l[-1:],
196: lambda l: [17, 38, 82] + l + [1, 55, 27],
197: lambda l: [l.count(v) for v in l],
198: lambda l: sorted(set(l), reverse=True),
199: lambda l: [x for iv in enumerate(sorted(l), 1) for x in iv],
200: lambda l: sorted(v // 10 for v in l),
201: lambda l: [v for v in l if v > l[0]] + [v for v in l if v < l[0]],
202: lambda l: [i for i, v in enumerate(l, 1) if v % 2 == 0],
203: lambda l: [min(l) * i for i in range(1, len(l) + 1)] if l else [],
204: lambda l: [a for a, b in pairwise(l) if b == 0],
205: lambda l: [prod([v for v in l if v % 4 == 0])],
206: lambda l: (lambda a, b: [v for v in l if a < v < b])(*sorted(l[:2])),
207: lambda l: [a + b for a, b in zip(l, l[::-1])],
208: lambda l: l[max(len(l) - l[-1], 0):],
209: lambda l: _ins(sorted(l), 3, min(l) + max(l)),
210: lambda l: _ins(_uniq(l), l[0], l[-1]),
211: lambda l: _ins(l[::-1], len(l) - 2, l[3], l[4]),
212: lambda l: _ins(l, 3, 3, 3, 3),
213: lambda l: sorted(l)[:3],
214: lambda l: _drop(l, 1, l[0] + 1),
215: lambda l: _put(l, l[0] + 1, len(l))[1:],
216: lambda l: sorted(l, key=lambda v: v // 10),
217: lambda l: sorted(l, key=lambda v: v % 10),
218: lambda l: [v for v in l[1:] if v == l[0]],
219: lambda l: l[::-1][::2][::-1],
220: lambda l: [v * (3 if len(l) % 2 else 2) for v in l],
221: lambda l: [sum(v for v in l if v % 2 == 0)],
222: lambda l: [len(l)] * len(l),
223: lambda l: [v % 10 * 10 + v // 10 for v in l],
224: _zig,
225: lambda l: l[2:-2],
226: lambda l: l[l[0]:max(len(l) - l[-1], 0)],
227: lambda l: _uniq(x for ab in zip(l, l[::-1]) for x in ab),
228: _so_far,
229: lambda l: l[::-1][:l[0]],
230: lambda l: _up(min(l), max(l), 2),
231: lambda l: sorted(Counter(l).values()),
232: lambda l: [sum(l) // len(l)],
233: lambda l: list(Counter(l).values()),
234: _repeats,
235: _runs,
236: lambda l: [v // 2 for v in l if v % 2 == 0],
237: lambda l: list(accumulate(_uniq(l))),
238: _once,
239: lambda l: [len(l) - len(set(l))],
240: lambda l: [l.count(len(l))],
241: lambda l: [sum(v % 2 == 0 for v in l)],
242: lambda l: _fan(sorted(set(l), reverse=True)),
243: lambda l: [sum(v % 2 for v in l)],
244: lambda l: [l.count(3)],
245: lambda l: [l[1:].count(l[0])],
246: lambda l: [len(set(l))],
247: lambda l: l[:l.index(0)] if 0 in l else l,
248: lambda l: l[len(l) - l[::-1].index(0):] if 0 in l else l,
249: lambda l: [g[0] for g in _groups(l) if g],
250: lambda l: _flat(g[::-1] for g in _groups(l)),
}


def raw(name, values):
    """The source's function itself: list of integers in, list of integers out."""
    return [int(v) for v in RAW[int(name[1:])](list(values))]


def apply(name, s):
    """Integer array [n, 8] -> integer array [n, 8] with values 0..9.

    First 8 output values, filled up with 0, each replaced by the last digit of its absolute value.
    """
    f = RAW[int(name[1:])]
    s = np.asarray(s)
    zeros = [0] * 8
    out = [(list(f(l)) + zeros)[:8] for l in s.tolist()]
    return (np.abs(np.array(out, dtype=np.int64).reshape(len(s), 8)) % 10).astype(np.int64)
