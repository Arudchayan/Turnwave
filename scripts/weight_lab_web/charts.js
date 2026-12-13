// Canvas plots share the page's theme and always use explicit units and scales.
export function plotTheme() {
  const style = getComputedStyle(document.documentElement);
  const colors = {};
  for (const name of ["ink", "muted", "positive", "negative", "matrix-zero", "plot-grid"]) {
    colors[name] = style.getPropertyValue("--color-" + name).trim();
  }
  return {
    colors,
    font: style.getPropertyValue("--font-body").trim(),
  };
}

function prepareCanvas(canvas, height) {
  const width = canvas.getBoundingClientRect().width || 480;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.style.height = height + "px";
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const context = canvas.getContext("2d");
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  return {context, width, height};
}

export function drawHeatmap(canvas, values, options) {
  const {context, width, height} = prepareCanvas(canvas, options.height || 250);
  const {colors, font} = plotTheme();
  const left = 58;
  const top = 18;
  const bottom = 48;
  const right = 18;
  const rows = values.length;
  const columns = values[0].length;
  const cellWidth = (width - left - right) / columns;
  const cellHeight = (height - top - bottom) / rows;
  const scale = options.scale || 1;

  context.clearRect(0, 0, width, height);
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const value = values[row][column];
      const color = value < 0 ? colors.negative : colors.positive;
      const strength = Math.min(100, Math.abs(value / scale) * 100);
      context.fillStyle = `color-mix(in oklab, ${color} ${strength}%, ${colors["matrix-zero"]})`;
      context.fillRect(
        left + column * cellWidth,
        top + row * cellHeight,
        cellWidth + 0.1,
        cellHeight + 0.1,
      );
    }
  }

  context.strokeStyle = colors.ink;
  context.lineWidth = 2;
  if (options.highlightRow >= 0) {
    context.strokeRect(left, top + options.highlightRow * cellHeight, columns * cellWidth, cellHeight);
  }
  if (options.highlightColumn >= 0) {
    context.strokeRect(left + options.highlightColumn * cellWidth, top, cellWidth, rows * cellHeight);
  }

  context.fillStyle = colors.muted;
  context.font = "12px " + font;
  context.textAlign = "center";
  context.fillText(options.xLabel, width / 2, height - 5);
  context.save();
  context.translate(14, height / 2);
  context.rotate(-Math.PI / 2);
  context.fillText(options.yLabel, 0, 0);
  context.restore();
  context.textAlign = "left";
  context.fillText(options.xStart ?? "0", left, height - 26);
  context.textAlign = "right";
  context.fillText(options.xEnd ?? String(columns - 1), width - right, height - 26);
  context.textAlign = "center";
  context.fillText(options.yStart ?? "0", left - 16, top + 10);
  context.fillText(options.yEnd ?? String(rows - 1), left - 16, height - bottom);
  return {left, top, cellWidth, cellHeight, rows, columns, width, height};
}

export function drawPlot(canvas, values, options) {
  const canvasSize = prepareCanvas(canvas, 230);
  const {context} = canvasSize;
  const {colors, font} = plotTheme();
  const left = 58;
  const right = 14;
  const top = 18;
  const bottom = 44;
  const width = canvasSize.width - left - right;
  const height = canvasSize.height - top - bottom;
  const maximum = Math.max(...values, 1e-30);

  context.clearRect(0, 0, canvasSize.width, canvasSize.height);
  context.font = "11px " + font;
  for (let index = 0; index <= 3; index++) {
    const y = top + index * height / 3;
    context.strokeStyle = colors["plot-grid"];
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(canvasSize.width - right, y);
    context.stroke();
    context.fillStyle = colors.muted;
    context.textAlign = "right";
    context.fillText(options.format(maximum * (1 - index / 3)), left - 6, y + 4);
  }

  context.fillStyle = colors.positive;
  context.strokeStyle = colors.positive;
  context.lineWidth = 2;
  context.beginPath();
  values.forEach((value, index) => {
    const x = left + (index + 0.5) * width / values.length;
    const y = top + height * (1 - value / maximum);
    if (options.bars) {
      context.fillRect(x - width / values.length / 2, y, Math.max(1, width / values.length - 1), top + height - y);
    } else if (index === 0) {
      context.moveTo(x, y);
    } else {
      context.lineTo(x, y);
    }
  });
  if (!options.bars) context.stroke();

  context.fillStyle = colors.muted;
  context.textAlign = "left";
  context.fillText(options.xStart, left, canvasSize.height - 24);
  context.textAlign = "right";
  context.fillText(options.xEnd, canvasSize.width - right, canvasSize.height - 24);
  context.textAlign = "center";
  context.fillText(options.xLabel, left + width / 2, canvasSize.height - 4);
  context.save();
  context.translate(12, top + height / 2);
  context.rotate(-Math.PI / 2);
  context.fillText(options.yLabel, 0, 0);
  context.restore();
}

export function drawSeries(canvas, series, options) {
  const {context, width, height} = prepareCanvas(canvas, 280);
  const {colors, font} = plotTheme();
  const left = 64;
  const top = 16;
  const plotWidth = width - left - 18;
  const plotHeight = height - top - 50;
  const points = series.flatMap(item => item.points);
  const xMin = Math.min(...points.map(point => point.x), 0);
  const xMax = Math.max(...points.map(point => point.x), 0.01);
  let yMin = Math.min(...points.map(point => point.y), 0);
  let yMax = Math.max(...points.map(point => point.y), 0);
  if (yMin === yMax) {
    yMin -= 0.5;
    yMax += 0.5;
  }
  const yRange = yMax - yMin;
  const x = value => left + (value - xMin) / (xMax - xMin) * plotWidth;
  const y = value => top + (yMax - value) / yRange * plotHeight;
  context.clearRect(0, 0, width, height);
  context.font = "11px " + font;
  context.fillStyle = colors.muted;
  for (let tick = 0; tick <= 4; tick++) {
    const value = yMin + tick * yRange / 4;
    context.strokeStyle = colors["plot-grid"];
    context.beginPath();
    context.moveTo(left, y(value));
    context.lineTo(left + plotWidth, y(value));
    context.stroke();
    context.textAlign = "right";
    context.fillText(options.format(value), left - 6, y(value) + 4);
  }
  for (const item of series) {
    context.strokeStyle = item.dashed ? colors.negative : colors.positive;
    context.lineWidth = 2;
    context.setLineDash(item.dashed ? [5, 4] : []);
    context.beginPath();
    item.points.forEach((point, index) => {
      if (index === 0) context.moveTo(x(point.x), y(point.y));
      else context.lineTo(x(point.x), y(point.y));
    });
    context.stroke();
  }
  context.setLineDash([]);
  context.fillStyle = colors.muted;
  context.textAlign = "left";
  context.fillText(options.format(xMin), left, height - 29);
  context.textAlign = "right";
  context.fillText(options.format(xMax), left + plotWidth, height - 29);
  context.textAlign = "center";
  context.fillText(options.xLabel, left + plotWidth / 2, height - 6);
  context.save();
  context.translate(13, top + plotHeight / 2);
  context.rotate(-Math.PI / 2);
  context.fillText(options.yLabel, 0, 0);
  context.restore();
}
