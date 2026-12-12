"""Image loading, frozen split, inference and export helpers for Appendix E."""

import io

import numpy as np
import onnxruntime as ort
import torch


def image_data(path):
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(path, columns=["image", "label"])
    images = []
    for item in table["image"].to_pylist():
        contents = item["bytes"] if isinstance(item, dict) else item
        with Image.open(io.BytesIO(contents)) as image:
            pixels = np.asarray(image.convert("RGB"))
            if pixels.shape != (96, 96, 3):
                raise ValueError(f"Unexpected image shape: {pixels.shape}")
            images.append(pixels)
    return np.stack(images), np.asarray(table["label"].to_pylist())


def image_batch(images, indices, device):
    x = torch.as_tensor(images[indices], device=device).permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = x.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (x - mean) / std


def image_split(labels, random):
    fit, dev = [], []
    for label in np.unique(labels[labels >= 0]):
        rows = random.permutation(np.flatnonzero(labels == label))
        if len(rows) < 3:
            raise ValueError("Need at least three labelled examples per class for the pilot split")
        n = max(1, len(rows) // 5)
        dev.extend(rows[:n])
        fit.extend(rows[2*n:])
    held_out = set(np.flatnonzero(labels >= 0)) - set(fit)
    train = np.array([i for i in range(len(labels)) if i not in held_out])
    return train, np.array(fit), np.array(dev)


def read_embeddings(path, images, fit, dev):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def embed(rows):
        outputs = []
        for start in range(0, len(rows), 32):
            pixels = image_batch(images, rows[start:start + 32], "cpu").numpy()
            outputs.append(session.run(None, {input_name: pixels})[0])
        return torch.from_numpy(np.concatenate(outputs))

    train, test = embed(fit), embed(dev)
    if train.ndim != 2 or train.shape[1] != 1024 or not (train.isfinite().all() and test.isfinite().all()):
        raise ValueError(f"Unexpected embeddings from {path}")
    return train, test


def export(model, inputs, path):
    import onnxruntime as ort

    model = model.cpu().eval()
    inputs = tuple(item.cpu() for item in inputs)
    names = ["image"]
    dynamic = {"image": {0: "batch"}, "embedding": {0: "batch"}}
    torch.onnx.export(model, inputs, path, input_names=names, output_names=["embedding"],
                      dynamic_axes=dynamic, opset_version=17, dynamo=False)
    if path.stat().st_size > 20 * 1024**2:
        raise ValueError("ONNX exceeds the challenge size cap")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {name: item.numpy() for name, item in zip(names, inputs)})[0]
    with torch.no_grad():
        expected = model(*inputs).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=2e-4)
    extra = session.run(None, {"image": inputs[0][:1].numpy()})[0]
    np.testing.assert_allclose(extra, expected[:1], rtol=1e-3, atol=2e-4)
    return path.stat().st_size
