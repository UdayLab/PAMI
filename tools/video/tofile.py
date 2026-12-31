"""The data frame of an example as the text file that a user would have."""
def write(df,path):
    c=[str(x) for x in df.columns]; L=lambda v:[str(x) for x in (v if isinstance(v,(list,tuple)) else [v])]
    with open(path,'w') as f:
        for r in df.itertuples(index=False,name=None):
            d=dict(zip(c,r))
            if 'Transactions' in d:
                line='\t'.join(([str(d['TS'])] if 'TS' in d else [])+L(d['Transactions']))
                if 'fuzzyValues' in d: line+=':'+'\t'.join(L(d['fuzzyValues']))
            elif 'Neighbours' in d: line='\t'.join([str(d['items'])]+L(d['Neighbours']))
            elif c[0]=='items': line='\t'.join(map(str,r))
            else: line=None
            if line is None: break
            f.write(line+'\n')
        else: return
    df.astype(int).to_csv(path,sep='\t',index=False)          # a table of zeros and ones, with the items as header
