set "UNC=\\GeospectrumNAS\Remote Sensing\[3] GIS and RS Data\Data\Land Cover Map 2025"
(for /f "delims=" %F in ('forfiles /S /M *.shp /C "cmd /c echo @relpath" ^| findstr /i "\\Regional Data\\[^\\]*\.shp"') do @set "R=%F" & @call echo "%UNC%\%R:~3,-1%") > filelist.txt
type filelist.txt
ogrmerge -single -f VRT -o LandCoverMap_PH_2025.vrt --optfile filelist.txt -src_layer_field_name source_file
del filelist.txt