

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import math

# ------------------------------------------------------
# 1. UTILITIES
# ------------------------------------------------------

def clamp_int(x):
    return int(max(0, min(255, int(round(x)))))

def lagrange_eval(nodes_x, nodes_y, eval_x):
    total = 0.0
    n = len(nodes_x)
    for i in range(n):
        xi = nodes_x[i]
        yi = nodes_y[i]
        Li = 1.0
        for j in range(n):
            if j != i:
                Li *= (eval_x - nodes_x[j]) / (xi - nodes_x[j])
        total += yi * Li
    return total

def upsample_row_lagrange(row):
    n = len(row)
    if n < 5:
        out = []
        for i in range(n - 1):
            out.append(row[i])
            out.append((row[i] + row[i + 1]) // 2)
        out.append(row[-1])
        return np.array(out, dtype=np.uint8)

    out = []
    for i in range(n - 1):
        out.append(int(row[i]))
        idxs = [min(max(k,0), n-1) for k in range(i-2, i+3)]
        nodes_x = [-2,-1,0,1,2]
        nodes_y = [float(row[k]) for k in idxs]
        val = lagrange_eval(nodes_x, nodes_y, 0.5)
        out.append(clamp_int(val))

    out.append(int(row[-1]))
    return np.array(out, dtype=np.uint8)

def upsample_image_lagrange(img_arr):
    H, W, C = img_arr.shape

    wide = np.zeros((H, 2*W-1, C), dtype=np.uint8)
    for r in range(H):
        for c in range(C):
            wide[r, :, c] = upsample_row_lagrange(img_arr[r, :, c])

    H2, W2, C = wide.shape
    tall = np.zeros((2*H-1, W2, C), dtype=np.uint8)
    for c in range(W2):
        for ch in range(C):
            tall[:, c, ch] = upsample_row_lagrange(wide[:, c, ch])

    return tall

# ------------------------------------------------------
# 2. BEZIER SAMPLING
# ------------------------------------------------------

def bezier5_samples(ctrl, step=0.1):
    samples = []
    t = 0
    while t <= 1 + 1e-9:
        b0 = (1 - t)**4
        b1 = 4*t*(1 - t)**3
        b2 = 6*t*t*(1 - t)**2
        b3 = 4*t**3*(1 - t)
        b4 = t**4
        val = b0*ctrl[0] + b1*ctrl[1] + b2*ctrl[2] + b3*ctrl[3] + b4*ctrl[4]
        samples.append(val)
        t += step
    return samples

# ------------------------------------------------------
# 3. EMBEDDING & EXTRACTION
# ------------------------------------------------------

def embed_bits_libc5_channel(channel_arr, bits, step=0.1):
    H, W = channel_arr.shape
    out = channel_arr.copy().astype(np.int32)
    bits = list(bits)
    bit_i = 0

    for r in range(H):
        row = out[r]
        blocks = W // 5

        for b in range(blocks):
            if bit_i >= len(bits):
                break

            i0 = b * 5
            block = row[i0:i0+5].astype(float)

            samples = bezier5_samples(block, step)
            rounded = [clamp_int(s) for s in samples]
            uniq = []
            for v in rounded:
                if v not in uniq:
                    uniq.append(v)

            for pos in (1,3):
                if bit_i >= len(bits):
                    break
                target = bits[bit_i]
                orig = int(row[i0 + pos])
                cand = [v for v in uniq if (v & 1) == target]

                if not cand:
                    bit_i += 1
                    continue

                best = min(cand, key=lambda v: abs(v-orig))
                out[r, i0 + pos] = best
                bit_i += 1

        if bit_i >= len(bits):
            break

    return np.clip(out,0,255).astype(np.uint8), bit_i


def extract_bits_libc5_channel(channel_arr, num_bits=None):
    H, W = channel_arr.shape
    bits = []

    for r in range(H):
        row = channel_arr[r]
        blocks = W // 5
        for b in range(blocks):
            i0 = b * 5
            for pos in (1,3):
                bits.append(row[i0+pos] & 1)
                if num_bits and len(bits) >= num_bits:
                    return bits[:num_bits]

    return bits


def embed_message(img, message):
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    up = upsample_image_lagrange(arr)

    bitstream = []
    for b in message:
        for i in range(8):
            bitstream.append((b>>(7-i)) & 1)

    new_chan, used = embed_bits_libc5_channel(up[:,:,0], bitstream)
    up[:,:,0] = new_chan

    return Image.fromarray(up), used


def extract_message(img, num_bytes):
    arr = np.array(img.convert("RGB"))
    bits = extract_bits_libc5_channel(arr[:,:,0])

    bits = bits[:num_bytes*8]
    out = bytearray()

    for i in range(num_bytes):
        byte = 0
        for j in range(8):
            byte = (byte<<1) | bits[i*8+j]
        out.append(byte)

    return bytes(out)

# ------------------------------------------------------
# 4. FIXED VISUALIZATION
# ------------------------------------------------------

def show_difference(original, watermarked):
    orig_rgb = original.convert("RGB")
    orig_up = Image.fromarray(upsample_image_lagrange(np.array(orig_rgb)))
    
    orig_arr = np.array(orig_up, dtype=np.int16)
    wm_arr = np.array(watermarked, dtype=np.int16)

    diff = np.abs(wm_arr - orig_arr).sum(axis=2)

    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("Original (Upsampled)")
    plt.imshow(orig_up)
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.title("Watermarked")
    plt.imshow(watermarked)
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.title("Difference Heatmap")
    plt.imshow(diff, cmap='inferno')
    plt.axis("off")

    plt.show()


def lsb_heatmap(img):
    arr = np.array(img)
    ch = arr[:,:,0] & 1

    plt.figure(figsize=(5,5))
    plt.title("LSB Plane (Red)")
    plt.imshow(ch, cmap='gray')
    plt.axis("off")
    plt.show()

# ------------------------------------------------------
# 6. WATERMARK DETECTION HELPERS
# ------------------------------------------------------

def lsb_statistics(channel_arr):
    data = channel_arr.flatten()
    lsbs = data & 1
    ones = np.sum(lsbs)
    zeros = len(lsbs) - ones
    ratio = ones / len(lsbs)

    print("\n[LSB Statistics]")
    print("Total pixels:", len(lsbs))
    print("Zeros:", zeros, "Ones:", ones)
    print("Ratio ones:", ratio)

    if ratio < 0.40 or ratio > 0.60:
        print("→ LSB distribution is biased: POSSIBLE WATERMARK")
    else:
        print("→ LSB distribution normal")


def block_pattern_test(channel_arr):
    H, W = channel_arr.shape
    ones = 0
    zeros = 0
    total = 0

    for r in range(H):
        for c in range(1, W, 5):
            zeros += ((channel_arr[r, c] & 1) == 0)
            ones += ((channel_arr[r, c] & 1) == 1)
            total += 1
        for c in range(3, W, 5):
            zeros += ((channel_arr[r, c] & 1) == 0)
            ones += ((channel_arr[r, c] & 1) == 1)
            total += 1

    ratio = ones / total

    print("\n[Block Pattern Test]")
    print("Checked positions:", total)
    print("Zeros:", zeros, "Ones:", ones)
    print("Ratio ones:", ratio)

    if ratio < 0.40 or ratio > 0.60:
        print("→ Block LSB positions show non-random structure: WATERMARK LIKELY")
    else:
        print("→ Block LSB structure looks natural")


def detect_known_message(img, expected_bytes):
    extracted = extract_message(img, num_bytes=len(expected_bytes))

    print("\n[Extraction Test]")
    print("Extracted:", extracted)
    print("Expected :", expected_bytes)

    if extracted == expected_bytes:
        print("→ Embedded watermark detected (matches expected message)")
        return True

    print("→ Extracted message does not match expected watermark")
    return False

# ------------------------------------------------------
# 7. RUN WATERMARKING
# ------------------------------------------------------

in_path = "vk.png"
msg = b"Hi"

src = Image.open(in_path)
watermarked, used = embed_message(src, msg)

print("Bits embedded:", used)

plt.figure(figsize=(10,5))
plt.subplot(1,2,1); plt.title("Original"); plt.imshow(src); plt.axis("off")
plt.subplot(1,2,2); plt.title("Watermarked"); plt.imshow(watermarked); plt.axis("off")
plt.show()

extracted = extract_message(watermarked, num_bytes=len(msg))
print("Extracted message:", extracted)

show_difference(src, watermarked)
lsb_heatmap(watermarked)

# ------------------------------------------------------
# 8. RUN DETECTORS
# ------------------------------------------------------

print("\n=== WATERMARK DETECTION ===")
arr = np.array(watermarked)

lsb_statistics(arr[:,:,0])
block_pattern_test(arr[:,:,0])
detect_known_message(watermarked, msg)
