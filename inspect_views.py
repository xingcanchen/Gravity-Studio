from studio import *
lab=Lab(True)
lab.teach=True
sheet=Image.new('RGB',(1600,1800))
for i in range(7):
    lab.select(i)
    lab.advance([900,480,340,190,0,400,345][i])
    lab.hud()
    lab.draw()
    print(i,lab.c.error)
    im=lab.r.image()
    im.save(OUT/f'view{i}.png')
    sheet.paste(im.resize((800,450)),(i%2*800,i//2*450))
sheet.save('views.jpg',quality=94)
