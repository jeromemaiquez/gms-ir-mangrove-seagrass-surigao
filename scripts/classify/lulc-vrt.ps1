(for /f "delims=" %F in ('dir /s /b *.shp ^| findstr /i "\\Regional Data\\[^\\]*\.shp$"') do @echo "%F") > filelist.txt
type filelist.txt
ogrmerge -single -f VRT -o LandCoverMap_PH_2025.vrt --optfile filelist.txt -src_layer_field_name source_file
del filelist.txt