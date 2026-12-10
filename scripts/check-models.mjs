import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { predictID3,predictGaussian,predictDocument,predictHeart,predictKNN,multiplyMatrix } from '../dist/engines.js';
const lab=JSON.parse(readFileSync(new URL('../dist/assets/lab-data.json',import.meta.url),'utf8'));
assert.equal(lab.experiments.length,8);
let checks=0;
for(const row of lab.datasets.weather.rows){const sample=Object.fromEntries(lab.datasets.weather.columns.map((name,i)=>[name,row[i]]));assert.equal(predictID3(lab.models.id3,sample).label,sample.play);checks++;}
assert.equal(predictID3(lab.models.id3,{outlook:'unseen'}).label,'yes');checks++;
const gaussian=lab.models.gaussian,naiv=lab.datasets.naiv;
assert.deepEqual(lab.experiments[1].datasets,['naiv']);
assert.deepEqual(lab.experiments[1].uploadDatasets,['naiv']);
assert.deepEqual(naiv.columns,['glucose','bloodpressure','diabetes']);
assert.equal(naiv.count,995);
assert.equal(gaussian.trainCount,796);
assert.equal(new Set(gaussian.testRows).size,199);
let naiveCorrect=0;
const matrix=[[0,0],[0,0]];
gaussian.testRows.forEach((row,i)=>{
 const [glucose,bloodpressure,actual]=naiv.rows[row];
 const result=predictGaussian(gaussian,[glucose,bloodpressure]);
 assert.ok(Math.abs(result.probabilities.reduce((a,b)=>a+b)-1)<1e-12);
 assert.equal(result.label,gaussian.predictions[i]);
 matrix[actual][result.label]++;
 naiveCorrect+=Number(result.label===actual);
 checks++;
});
assert.deepEqual(gaussian.matrix,matrix);
assert.equal(naiveCorrect,188);
assert.match(lab.experiments[1].output,/Accuracy of Naive Bayes classifier: 94\.47%/);
assert.equal(predictDocument(lab.models.document,'Congratulations! Claim your free cash prize now').label,'spam');
assert.equal(predictDocument(lab.models.document,'Can we meet at the library after class?').label,'ham');checks+=2;
assert.deepEqual(lab.models.document.matrix,[[3850,18],[79,511]]);
assert.equal(lab.models.document.testCount,4458);
assert.deepEqual(lab.models.heart.matrix,[[31,6],[8,42]]);
assert.equal(lab.models.heart.predictions.length,87);
assert.equal(lab.models.clustering.silhouette.kmeans.toFixed(3),'0.460');
assert.equal(lab.models.clustering.silhouette.em.toFixed(3),'0.475');
assert.equal(lab.models.knn.predictions.filter(row=>row.correct).length,59);
assert.equal(lab.models.logistic.matrix[0][0]+lab.models.logistic.matrix[1][1],170);
assert.equal(lab.models.logistic.testCount,231);
const heart=lab.models.heart;
const first=predictHeart(heart,heart.defaultRaw);assert.ok(Math.abs(first.probabilities[1]-heart.firstPresence)<1e-12);checks++;
for(const expected of heart.predictions){const row=lab.datasets.heart.rows[expected.row];const raw=Object.fromEntries(lab.datasets.heart.columns.map((name,i)=>[name,row[i]]));const actual=predictHeart(heart,raw);assert.equal(actual.label,expected.predicted);assert.ok(Math.abs(actual.probabilities[1]-expected.p_presence)<1e-12);checks++;}
for(const expected of lab.models.knn.predictions){const raw=lab.datasets.iris_cv.rows[expected.row].slice(0,4);assert.equal(predictKNN(lab.models.knn,raw,3).label,expected.predicted);checks++;}
assert.deepEqual(multiplyMatrix([1,2,3,4]),[7,10,15,22]);checks++;
const validationRows=lab.models.cv.folds.flatMap(f=>f.validationRows);assert.equal(validationRows.length,150);assert.equal(new Set(validationRows).size,150);checks++;
for(const probabilities of lab.models.clustering.memberships)assert.ok(Math.abs(probabilities.reduce((a,b)=>a+b)-1)<1e-9);
for(const exp of lab.experiments){
 assert.match(exp.source,/^def main\(/m);
 assert.ok(exp.output.trim().length>100);
 assert.ok(exp.uploadDatasets.length);
 assert.equal(exp.source,readFileSync(new URL('../dist/assets/'+exp.filename,import.meta.url),'utf8'));
}
console.log(`PASS: ${checks} model checks, all 199 Naive Bayes predictions, 87 heart posteriors and 60 KNN test predictions match Python; full data and source present.`);
