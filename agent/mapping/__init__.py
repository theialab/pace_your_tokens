"""A live episode's map: sensor captures folded into floor cells, areas and frontiers.

- `agent.mapping.projection` -- depth and semantic buffers to world voxels. numpy only.
- `agent.mapping.object_category` -- ScanNet-200 detector classes to map colour buckets. Pure text.
- `agent.mapping.relations` -- the vendored VLA-3D containment algorithm. Pure geometry.
- `agent.mapping.areas` -- IPA Voronoi regions projected into persistent live areas.
- `agent.mapping.frontier` -- surveyed floor cells to the ways out of a room. Pure
  integer arithmetic, so a frontier is computable from an archived episode alone.
- `agent.mapping.floor_paths` -- shortest paths over one floor's observed walkable cells.
- `agent.mapping.open_floor` -- surveyed floor positions that offer another camera pose.
- `agent.mapping.object_groups` -- nearby observed-object groups inside surveyed rooms.
- `agent.mapping.mapshot` -- one floor of a survey as a PNG a reader can point at.
  pillow only.
- `agent.mapping.nav` -- an episode record projected into the fog-of-war view.
- `agent.mapping.visual_memory` -- each capture's frames and cells, persisted beside the episode.
- `agent.mapping.wire` -- the models the live action ports carry, the bulky ones on
  msgpack.
- `agent.mapping.replay_video` -- a live episode's replay as an MP4 video.
"""

from __future__ import annotations


#: Metres between a walk's captures, one ``move_forward``; also the gap since a
#: look before unsurveyed ground pauses a playable walk.
SURVEY_GAP_M = 0.25
