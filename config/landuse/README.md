# Inland water on the NZ Alps grid

The [domain](../profiles/domains/nz-alps-1p5km-v1.yaml) pins a [sparse correction](nz-alps-1p5km-v1.json)
to the UCAR 30″ MODIS tiles. Each pair gives a zero-based byte offset and replacement
category. Geogrid reads private tiles so LANDUSEF, LU_INDEX, LANDMASK and fields masked
by land use share one coastline and lake mask.

[Rebuild](rebuild.py) uses the fraction of each 1.5 km Lambert cell covered by
LINZ Topo50 lake, pond and river polygons. Water wins at 50%, matching
[WPS](https://github.com/wrf-model/WPS/blob/v4.7.0/geogrid/src/process_tile_module.F#L569-L591).
Cells with ocean pixels or an ocean neighbour keep their original categories.
A former lake pixel takes the modal land class of the nearest square of stock
pixels containing land. Ties use the lowest category. Each inland 3×3 block
also preserves the 4.5 km water vote by adjusting counts within child majorities.

WPS v4.7.0 replay over the 267 × 204 published cells recovered all 779
majority-lake cells, up from 530. Lake labels below 50% water fell from 1,441
to seven in the coastal buffer. Both nests retained every ocean fraction.

## Regeneration

Use the [UCAR MODIS archive](https://www2.mmm.ucar.edu/wrf/src/wps_files/modis_landuse_20class_30s_with_lakes.tar.bz2)
and the EPSG:4326 GeoJSON files below. The JSON pins the source index and both tiles.
[Attribution](../../THIRD_PARTY_NOTICES.txt) covers the derived pixels.

| File | SHA-256 |
| --- | --- |
| lakes-50293.geojson | 8e7a6cd96559d1c7511e6a278a44791348a6b0e2c2d1cbe9d7f62083b4700d65 |
| ponds-50310.geojson | c842a7708302344b21fdf007756c41987c22645231521f137e1967448047d79d |
| river_polygons-50328.geojson | 54c8e07a679f08d8666077752caf87b0c22a6781fd1ac1f605c8a47e3175776b |

Capture exact pixel membership on a serial, stock LANDUSEF-only geogrid run
with both domains. In [proc_point_module.F](https://github.com/wrf-model/WPS/blob/v4.7.0/geogrid/src/proc_point_module.F),
insert this line before each of the four increments of
`dst_array(x_dest,y_dest,int(tile_array(i,j,min_k)))` in a temporary build.

```fortran
write(71,*) end_x, i, j, x_dest, y_dest, int(tile_array(i,j,min_k))
```

```sh
uv run config/landuse/rebuild.py fort.71 "$LINZ_DIR" "$MODIS_DIR" /tmp/rebuilt.json
cmp /tmp/rebuilt.json config/landuse/nz-alps-1p5km-v1.json
```
