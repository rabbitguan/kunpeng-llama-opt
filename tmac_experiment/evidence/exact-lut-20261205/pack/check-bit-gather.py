from itertools import product

for nibbles in product(range(16), repeat=4):
    word = sum(nibble << (8 * i) for i, nibble in enumerate(nibbles))
    for bit in range(4):
        lanes = (word >> bit) & 0x01010101
        actual = (lanes * 0x01020408 & 0xffffffff) >> 24
        expected = sum(((nibble >> bit) & 1) << i for i, nibble in enumerate(nibbles))
        assert actual == expected
print('Passed all 65536 patterns for each of four bit planes.')
