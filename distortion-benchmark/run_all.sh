set -x
for i in 19120224 8263308 19120253 5732002 7578540 7578547 7578552 19228172 19227399 16641601 10135236 15887293; do python3 measure.py real_$i /home/user/dl/pexels/$i.mp4 --dur-s 6 --start-s 1; done
python3 measure.py ours_house_orbit /mnt/project-files/upscale4k/house-3d/house_orbit_4k.mp4
python3 measure.py ours_house_pushin /mnt/project-files/upscale4k/house-3d/house_pushin_4k.mp4 --dur-s 6
python3 measure.py ours_house_pushin_two_stills /mnt/project-files/upscale4k/house-3d/house_pushin_two_stills_4k.mp4 --dur-s 6
python3 measure.py ours_bedroom_v1 /mnt/project-files/upscale4k/bedroom-3d/bedroom_flythrough_1080p.mp4 --dur-s 6
python3 measure.py ours_bedroom_v2 /mnt/project-files/upscale4k/bedroom-3d/bedroom_flythrough_v2_modelled_bed.mp4 --dur-s 6
python3 measure.py ours_bedroom_v3_sam3d /mnt/project-files/upscale4k/bedroom-3d/sam3d/bedroom_flythrough_v3_3d_furniture.mp4 --dur-s 6
python3 measure.py seedance_kitchen /mnt/project-files/upscale4k/facerefine/src/head_turn_test2.mp4 --dur-s 6
python3 measure.py seedance_zoom /mnt/project-files/upscale4k/zoomtest/zoom_test_original.mp4 --dur-s 6
python3 measure.py seedance_zoom_upscaled /mnt/project-files/upscale4k/zoomtest/zoom_test_4k_v2.mp4 --dur-s 6
for s in room kitchen garden counter; do python3 measure.py photos_$s /home/user/dl/mip360/$s/images --max-frames 40; done
