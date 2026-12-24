#!/bin/sh
# build dist/svc-insights_<ver>.deb from the files in this directory (layout like kaos-telemetry-agent: files in /var and /etc, postinst copies them to /flash/svc-insights)
set -e
D=$(cd "$(dirname "$0")" && pwd)
V=$(sed -n 's/^Version: //p' $D/pkg/DEBIAN/control)
# pkgmgr (package_manager Check_Dependency_Simple) needs "Depends: aos-base (>= <AOS version>)" as the first
# Depends entry, with the AOS major version of the target image. Override: AOS_DEP="8.11.3-100" sh build_deb.sh
AOS_DEP=${AOS_DEP:-}
W=$(mktemp -d); chmod 755 $W
mkdir -p $W/DEBIAN $W/var/svc-insights $W/etc/svc-insights
cp $D/pkg/DEBIAN/control $D/pkg/DEBIAN/postinst $D/pkg/DEBIAN/prerm $D/pkg/DEBIAN/postrm $W/DEBIAN/
cp $D/svc_detector.py $D/svc_ml.py $D/svc_models.py $D/svc_traffic.py $D/svc_insights.py $W/var/svc-insights/
cp $D/pkg/etc/svc-insights.sh $D/pkg/etc/svc-insights.conf $W/etc/svc-insights/
chmod 755 $W/DEBIAN/postinst $W/DEBIAN/prerm $W/DEBIAN/postrm $W/etc/svc-insights/svc-insights.sh
[ -n "$AOS_DEP" ] && sed -i "s/^Depends: aos-base (>= [^)]*)/Depends: aos-base (>= $AOS_DEP)/" $W/DEBIAN/control
(cd $W && find var etc -type f | xargs md5sum > DEBIAN/md5sums)
mkdir -p $D/dist
dpkg-deb --root-owner-group -Zgzip --build $W $D/dist/svc-insights_${V}_all.deb
rm -rf $W
ls -la $D/dist/svc-insights_${V}_all.deb
