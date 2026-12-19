"""La-JEPA, Table 11. One random draw per observation window, RGB uint8."""

import cv2
import numpy as np


def photometric(clip, rng):
    # A shared set of factors for both cameras and all frames. Do not mix
    # their contrast statistics. Stack vertically only for pointwise operations.
    brightness, contrast, saturation = rng.uniform(0.7, 1.3, 3)
    hue = round(180 * rng.uniform(-0.03, 0.03))
    gamma = rng.uniform(0.8, 1.25)
    x = np.arange(256)
    value = np.clip(255 * (brightness * x / 255) ** gamma, 0, 255)
    lut = np.stack(((x + hue) % 180, np.minimum(x * saturation, 255), value), axis=1)
    h, w = clip.shape[-3:-1]
    stacked = clip.reshape(-1, w, 3)
    hsv = cv2.cvtColor(stacked, cv2.COLOR_RGB2HSV)
    rgb = cv2.cvtColor(
        cv2.LUT(hsv, lut.round().astype(np.uint8).reshape(256, 1, 3)), cv2.COLOR_HSV2RGB
    )
    for frame in rgb.reshape(-1, h, w, 3):
        center = cv2.mean(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))[0]
        cv2.addWeighted(frame, contrast, frame, 0, (1 - contrast) * center, dst=frame)
    return rgb.reshape(clip.shape)


def motion_kernel(length, angle):
    """Integrate a centred shutter path of 'length' pixels at subpixel resolution."""
    radius = int(np.ceil(length / 2))
    samples = int(length * 16)
    distance = (np.arange(samples) + 0.5) * length / samples - length / 2
    x = radius + distance * np.cos(angle)
    y = radius + distance * np.sin(angle)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x - ix, y - iy
    kernel = np.zeros((2 * radius + 1,) * 2, np.float32)
    for row, wy in ((iy, 1 - dy), (iy + 1, dy)):
        for col, wx in ((ix, 1 - dx), (ix + 1, dx)):
            np.add.at(kernel, (row, col), wx * wy)
    return kernel / kernel.sum()


def corrupt(view, rng):
    # Filter each frame separately so adjacent times never bleed into each other.
    kind = rng.integers(3)
    if kind == 0:
        sigma = rng.uniform(0.5, 6)
        for frame in view:
            cv2.GaussianBlur(frame, (0, 0), sigma, dst=frame)
    elif kind == 1:
        length = rng.integers(5, 21)
        angle = rng.uniform(0, np.pi)
        kernel = motion_kernel(length, angle)
        for frame in view:
            cv2.filter2D(frame, -1, kernel, dst=frame)
    else:
        h, w = view.shape[1:3]
        opacity = rng.uniform(0.2, 0.6)
        contrast = rng.uniform(0.5, 0.9)
        size = rng.integers(4, 9)
        gray = rng.uniform(0.5, 1, (size, size)).astype(np.float32)
        fog = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        bias = (1 - opacity) * (1 - contrast) * 127.5 + 255 * opacity * fog
        view[:] = np.rint(view.astype(np.float32) * ((1 - opacity) * contrast) + bias)


def rotate(view, rng):
    h, w = view.shape[1:3]
    f = 0.5 * h / np.tan(np.deg2rad(45 / 2))
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    yaw, pitch, roll = np.deg2rad(rng.uniform(-1, 1, 3) * [4, 4, 3])
    ry = cv2.Rodrigues(np.array([0, yaw, 0]))[0]
    rx = cv2.Rodrigues(np.array([pitch, 0, 0]))[0]
    rz = cv2.Rodrigues(np.array([0, 0, roll]))[0]
    transform = K @ rz @ ry @ rx @ np.linalg.inv(K)
    for frame in view:
        frame[:] = cv2.warpPerspective(
            frame,
            transform,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def augment(clip, step, slot):
    """Return a [2,T,H,W,3] window. Never modify a source array or training RNG."""
    rng = np.random.default_rng([1912, step, 811, slot])
    if rng.random() < 0.30:
        return clip
    color, corruption, rotation = rng.random(3) < [0.6, 0.5, 0.5]
    result = photometric(clip, rng) if color else clip.copy()
    if corruption:
        corrupt(result[0], rng)
    if rotation:
        rotate(result[0], rng)
    return result
