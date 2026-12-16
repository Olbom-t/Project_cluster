from check import *
import zipfile,shutil,openpyxl
dl=Path('/workspace/shared/downloads')
for name in ['report.pdf','method.pdf','Validation.xlsx']:
 shutil.copyfile(out/name,dl/('Coordinates_final_'+name))
wb=openpyxl.load_workbook(out/'Validation.xlsx',read_only=True)
assert len(wb.sheetnames)==13 and wb['Повторы партий'].max_row==11104 and wb['Входы'].max_row==98
assert wb['Цель'].cell(3,6).value==21363/22182
m=pd.read_csv(out/'metrics.csv')
for _,part in m.groupby(['model','state','tag','rep']):
 total=part[part.id==0].iloc[0]; one=part[part.id!=0]
 assert len(one)==12 and total.n==one.n.sum()==22182 and total.hit==one.hit.sum()
 assert np.isclose(total.mae,np.average(one.mae,weights=one.n))
 assert np.isclose(total.pairMAE,np.average(one.pairMAE,weights=one.pairs))
 assert np.isclose(total.c10,total.hit/total.n)
 assert total.pairs==3605315
files=[*P.glob('*.tex'),*P.glob('*.py'),*P.glob('*.md'),*P.glob('*.sha256'),P/'build.sh',P/'requirements.txt',*out.glob('*')]
files+=[A/str(i)/name for i in ids for name in ['run0.npz','input.csv']]
files+=[P.parent/name for name in ['hellinger_all/results/summary.csv','hellinger_all/README.md','hellinger_selection/noise_tree.py','hellinger_selection/frozen.py','hellinger_selection/PROTOCOL.md','local_coordinates/audit.py','local_coordinates/stability.py','local_coordinates/model.py','local_coordinates/results/metrics.csv','local_coordinates/results/trials.csv','local_coordinates/results/G_models.json','local_coordinates/README.md','local_a18/README.md','hellinger_width/README.md','dimensional_selection/METHOD.md','v12/METHOD.md']]
dest=dl/'Coordinates_final.zip'
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for file in files:z.write(file,file.relative_to(P.parent))
with zipfile.ZipFile(dest) as z:
 assert z.testzip() is None
 print('OK',len(z.namelist()))
