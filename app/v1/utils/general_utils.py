DEFECTS_THRESHOLD=0.2

def select_defects(data:list):
    # [:2] returns the bigest probabilities
    two_defects = [(sorted(items['classificação'][0].items(), key=lambda x: x[1], reverse=True)[:][:2]) 
                    for items in data]
    list_of_defects = []
    for defects in two_defects:
        for d in defects:
            if d[1]>=DEFECTS_THRESHOLD:
                list_of_defects.append(d[0])
    return set(list_of_defects)

def select_defects_from_counts(data:list, id2label:dict):
    list_of_defects = []
    for idx, count in enumerate(data):
        if count>=DEFECTS_THRESHOLD:
            list_of_defects.append(id2label[idx])
    return set(list_of_defects)

def create_description(data, sku_result, label):

    description_avaria=f"{sku_result['product_type_cls']['product_type']} {sku_result['brand_cls']['brand']} na cor {sku_result['color_cls']['color']}- Produto com algumas avarias como:"
    description_without_avaria=f"{sku_result['product_type_cls']['product_type']} {sku_result['brand_cls']['brand']} na cor {sku_result['color_cls']['color']}- Produto sem avarias"
    # print(f'description_avaria: {description_avaria}')
    # print(label, data)

    if not(len(data)==1 and label in data):
        if len(data)>1:    
            for idx, d in enumerate(data):
                if idx < len(data)-1:                
                    description_avaria+= f" {d}s,"
                else:
                    description_avaria=description_avaria[:-1]
                    description_avaria+= f" e {d}s"
        else:        
            description_avaria+=f" {list(data)[0]}s"
    else:
        return description_without_avaria
    return description_avaria