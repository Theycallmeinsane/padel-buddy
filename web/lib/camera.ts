/** A broadcast's replay or close-up at match time ``t``: the court lines don't fit that picture. */
export function offCamera(spans: [number, number][] | undefined, t: number): boolean {
  if (!spans?.length) return false;
  let lo = 0;
  let hi = spans.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (spans[mid][1] < t) lo = mid + 1;
    else if (spans[mid][0] > t) hi = mid - 1;
    else return true;
  }
  return false;
}
