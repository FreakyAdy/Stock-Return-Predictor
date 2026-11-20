export type XY = { x: number[]; y: (number | null)[] };

/** Largest Triangle Three Buckets preserves endpoints and local shape at bounded cost. */
export function largestTriangleThreeBuckets(input: XY, threshold: number): XY {
  const length = Math.min(input.x.length, input.y.length);
  if (threshold >= length || threshold < 3) {
    const indices = length < 3 || threshold >= length ? Array.from({ length }, (_, i) => i) : [0, length - 1];
    return { x: indices.map((index) => input.x[index]), y: indices.map((index) => input.y[index]) };
  }
  const sampledX = [input.x[0]];
  const sampledY = [input.y[0]];
  const every = (length - 2) / (threshold - 2);
  let selected = 0;

  for (let bucket = 0; bucket < threshold - 2; bucket += 1) {
    const averageStart = Math.floor((bucket + 1) * every) + 1;
    const averageEnd = Math.min(Math.floor((bucket + 2) * every) + 1, length);
    let averageX = 0; let averageY = 0; let averageCount = Math.max(averageEnd - averageStart, 1);
    for (let index = averageStart; index < averageEnd; index += 1) {
      averageX += input.x[index]; averageY += input.y[index] ?? 0;
    }
    averageX /= averageCount; averageY /= averageCount;

    const rangeStart = Math.floor(bucket * every) + 1;
    const rangeEnd = Math.min(Math.floor((bucket + 1) * every) + 1, length - 1);
    const anchorX = input.x[selected]; const anchorY = input.y[selected] ?? 0;
    let maxArea = -1; let nextSelected = rangeStart;
    for (let index = rangeStart; index < rangeEnd; index += 1) {
      const area = Math.abs((anchorX - averageX) * ((input.y[index] ?? 0) - anchorY) - (anchorX - input.x[index]) * (averageY - anchorY));
      if (area > maxArea) { maxArea = area; nextSelected = index; }
    }
    sampledX.push(input.x[nextSelected]); sampledY.push(input.y[nextSelected]); selected = nextSelected;
  }
  sampledX.push(input.x[length - 1]); sampledY.push(input.y[length - 1]);
  return { x: sampledX, y: sampledY };
}

