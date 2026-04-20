run("Clear Results");
//run("");
//open("");
run("Remove Slice Labels");
rename("timelapse");
run("Set Scale...", "distance=0 known=0 pixel=1 unit=pixel");
run("Z Project...", "start=26 stop=30 projection=[Average Intensity]");
rename("stim.tif");
selectWindow("timelapse");
run("Z Project...", "start=11 stop=15 projection=[Average Intensity]");
rename("baseline.tif");
imageCalculator("Subtract create", "stim.tif","baseline.tif");
run("Find Maxima...", "noise=400 output=[Point Selection] exclude");
run("Measure");
a=newArray(0);
b=newArray(0);
for(i=0;i<nResults;i=i+1) {
x=getResult("X",i);
y=getResult("Y",i);
a = Array.concat(a,x);
b= Array.concat(b,y);
}
for (i=0;i<a.length;i=i+1) {
makeOval(a[i]-5,b[i]-5,10,10);
if (i<a.length) {
roiManager("Add");
}
}