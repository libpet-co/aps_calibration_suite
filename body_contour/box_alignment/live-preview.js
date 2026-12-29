// The bounds and clipped crops are exported by the vehicle's RawBandGeometry parser.
export function classifyPreview(data, geometry, origin) {
  const result = {bands:{}, hit_indices:[], background_indices:[]};
  const eps = geometry.epsilon;
  for (const r of geometry.regions) {
    const counts = {inside:0,background:0,hits:0};
    result.bands[r.name] = counts;
    for (let i=0; i<data.length; i+=4) {
      const x=data[i], y=data[i+1], z=data[i+2];
      if (x<r.low[0]-eps || x>r.high[0]+eps || y<r.low[1]-eps || y>r.high[1]+eps ||
          z<r.low[2]-eps || z>r.high[2]+eps) continue;
      if (x===origin[0] && y===origin[1] && z===origin[2]) continue;
      counts.inside++;
      const excluded = r.crops.some(([a,b]) =>
        x>=a[0] && x<b[0] && y>=a[1] && y<b[1] && z>=a[2] && z<b[2]);
      if (excluded) { counts.background++; result.background_indices.push(i/4); }
      else { counts.hits++; result.hit_indices.push(i/4); }
    }
  }
  return result;
}
