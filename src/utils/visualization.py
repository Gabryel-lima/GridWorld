import numpy as np
import imageio
from PIL import Image, ImageDraw, ImageFont
import io
import matplotlib
# Use non-interactive backend for headless environments (prevents Tk errors)
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def visits_to_heatmap(visits):
    """Converte dicionário de visitas {(x,y): count} em imagem RGB (numpy uint8).
    """
    if len(visits) == 0:
        # default small empty grid
        heat = np.zeros((5,5), dtype=np.float32)
    else:
        xs = [p[0] for p in visits.keys()]
        ys = [p[1] for p in visits.keys()]
        max_x = max(xs) + 1
        max_y = max(ys) + 1
        heat = np.zeros((max_x, max_y), dtype=np.float32)
        for (x,y), v in visits.items():
            heat[x, y] = v
        if heat.max() > 0:
            heat = heat / heat.max()

    fig, ax = plt.subplots(figsize=(3,3))
    ax.imshow(heat.T, origin='lower', cmap='hot')
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    return np.array(img)


def overlay_text_on_frames(frames, lines):
    """Overlay a list of text lines onto each frame (PIL draw). Returns new frames list."""
    out = []
    font = ImageFont.load_default()
    for f in frames:
        im = Image.fromarray(f.astype('uint8')) if f.dtype != np.uint8 else Image.fromarray(f)
        draw = ImageDraw.Draw(im, 'RGBA')
        # background rectangle
        padding = 6
        line_h = 10
        w, h = im.size
        rect_h = (len(lines) * (line_h + 2)) + padding
        draw.rectangle([0, 0, w, rect_h], fill=(0,0,0,120))
        # draw lines
        y = 2
        for line in lines:
            draw.text((4, y), str(line), fill=(255,255,255,255), font=font)
            y += line_h + 2
        out.append(np.array(im))
    return out


def save_gif(frames, path, fps=10):
    # frames: list of HxWx3 uint8 or float arrays
    fr = [np.asarray(f) for f in frames]
    # normalize/convert
    fr_uint8 = []
    for f in fr:
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        fr_uint8.append(f)
    # Ensure a reasonable minimum width for visualization (avoid tiny gifs)
    min_width = 480
    if len(fr_uint8) > 0:
        h, w = fr_uint8[0].shape[0], fr_uint8[0].shape[1]
        if w < min_width:
            scale = float(min_width) / float(w)
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            from PIL import Image
            resized = []
            for f in fr_uint8:
                im = Image.fromarray(f)
                im = im.resize((new_w, new_h), resample=Image.BILINEAR)
                resized.append(np.asarray(im))
            fr_uint8 = resized
    imageio.mimsave(path, fr_uint8, fps=fps)
    return path


def save_mp4(frames, path, fps=10):
    # Uses imageio-ffmpeg/ffmpeg; frames must be HxWx3 uint8
    fr = [np.asarray(f) for f in frames]
    fr_uint8 = []
    for f in fr:
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).astype(np.uint8)
        fr_uint8.append(f)
    # Ensure a reasonable minimum width for visualization (avoid tiny videos)
    min_width = 480
    if len(fr_uint8) > 0:
        h, w = fr_uint8[0].shape[0], fr_uint8[0].shape[1]
        if w < min_width:
            scale = float(min_width) / float(w)
            new_w = int(round(w * scale))
            new_h = int(round(h * scale))
            from PIL import Image
            resized = []
            for f in fr_uint8:
                im = Image.fromarray(f)
                im = im.resize((new_w, new_h), resample=Image.BILINEAR)
                resized.append(np.asarray(im))
            fr_uint8 = resized
    # imageio will select ffmpeg writer by extension
    imageio.mimsave(path, fr_uint8, fps=fps)
    return path
