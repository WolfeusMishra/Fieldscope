// Fieldscope browser API used by the website and Lyra.
export async function loadDetector() {
  for (const url of [
    'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js',
    'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js',
  ]) {
    await new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = url;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
  }
  return cocoSsd.load({base: 'lite_mobilenet_v2'});
}

export async function detect(model, source, threshold = 0.55) {
  const predictions = await model.detect(source, 20, threshold);
  return predictions.filter(item => item.score >= threshold);
}

export async function scan(model, source) {
  const predictions = await detect(model, source);
  return predictions.map(item => {
    const center = (item.bbox[0] + item.bbox[2] / 2) / source.videoWidth;
    const position = center < 1 / 3 ? 'left' : center > 2 / 3 ? 'right' : 'center';
    return {label: item.class, position};
  });
}
