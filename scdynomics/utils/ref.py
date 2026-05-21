#!/usr/bin/env python3
"""
Genome reference for scDynOmics

author: jy
"""	
import gzip
import logging
import warnings
import pandas as pd
import anndata as ad, hdf5plugin
import scdynomics.utils.json as JSON


log = logging.getLogger(__name__)



class Maker(object):
    """
    Load in GFF file and parse gene records
    Annotate TFs based on a given list
    and mitochrondrial genes based on Chromosome name

    Weird genes
    (not on standard chromosomes or mitochrondria)
    are removed by default
    """
    def __init__(self,
                 gff_path:str = None,
                 tf_list_path:str=None,
                 load_path:str=None,
                 gene_types:dict = {
                    'gene':None,
                    'ncRNA_gene':None,
                    'pseudogene':None,
                 },
                 trans_structure_types:dict = {
                    'exon':None,
                    'three_prime_UTR':None,
                    'five_prime_UTR':None,
                 },
                 cds_types:dict = {
                    'CDS':None,
                 },
                 remove_non_coding:bool=True,
                 remove_weird:bool=True,
                 exempt_chr:dict = {
                        'MT':True,
                        'X':True,
                        'Y':True,
                 },
                 promoter_tss_upstream:int=1500,
                 promoter_tss_downstream:int=500
                 ):
        self.gff_path = gff_path
        self.gene_types = gene_types
        self.trans_structure_types = trans_structure_types
        self.cds_types = cds_types
        self.promoter_tss_upstream = promoter_tss_upstream
        self.promoter_tss_downstream = promoter_tss_downstream

        # Read in TF list
        if tf_list_path is not None:
            self.tf_list_path = tf_list_path
            self.tf_dict = {
                tf: True for tf in pd.read_csv(tf_list_path, header=None)[0]
            }
        else:
            self.tf_dict = None
        
        # Load in gene records
        if self.gff_path is not None:
            assert load_path is None
            self.gene_dict = self.__load_genes(remove_weird, exempt_chr)
            self.trans_dict, temp_promoter_dict = self.__load_trans()
            self.protein_dict = self.__load_cds()

            if remove_non_coding:
                # Remove non-coding genes
                nc_genes = [
                    g for g, r in self.gene_dict.items()
                    if len(r['proteins']) == 0 and r['type'] != 'tf'
                ]
                for gene in nc_genes: self.gene_dict.pop(gene)

                # Remove non-coding transcripts
                nc_trans = list()
                for trans, rec in self.trans_dict.items():
                    if rec['gene'] not in self.gene_dict:
                        assert rec['protein'] is None
                        nc_trans.append(trans)
                for trans in nc_trans: self.trans_dict.pop(trans)
                
                # Check if all proteins have transcripts and genes
                for protein, rec in self.protein_dict.items():
                    assert rec['gene'] in self.gene_dict
                    assert rec['transcript'] in self.trans_dict
            
            self.promoter_dict = self.__load_promoter(
                temp_promoter_dict,
                remove_mt=False
            )
        else:
            self.gene_dict = dict()
            self.trans_dict = dict()
            self.protein_dict = dict()
            self.promoter_dict = dict()
        
        # Load in data
        if load_path is not None:
            assert self.gff_path is None
            data = JSON.decode(load_path)
            self.gene_dict = data['genes']
            self.trans_dict = data['trans']
            self.protein_dict = data['proteins']
            self.promoter_dict = data['promoters']

    def load_epdnew_tss(self, path:str):
        """
        Load in EPDnew TSS data

        WARNING:
        Due to the inconsistency with ENSEMBL GFF
        Not using this function for now
        """
        epdnew = pd.read_csv(
            path,
            sep = '\t',
            header = None
        )
        epdnew.columns = ['chr', 'type', 'Pos', 'Strand', 'weird', 'ID']
        epdnew['Name'] = [ele.split('..')[1] for ele in epdnew['ID']]
        epdnew.index = [ele.split('..')[0] for ele in epdnew['ID']]
        del epdnew['ID']
        del epdnew['weird']
        epdnew = epdnew.transpose().to_dict()

        # Correct TSS record based on EPDnew data
        for k,v in epdnew.items():
            if k in self.trans_dict:
                gff_tss = self.trans_dict[k]['tss']
                gff_strand = self.trans_dict[k]['strand']
                epd_tss = v['Pos']
                epd_strand = v['Strand']
                
                if gff_tss != epd_tss and gff_strand == epd_strand:
                    self.trans_dict[k]['tss'] = epd_tss
                
                if gff_strand != epd_strand:
                    # Need to do something here
                    log.warning(
                        f"Strand mismatch on {v['chr']} for {k}: "
                        f"{gff_strand} -> {epd_strand}"
                    )
            else:
                continue
        return

    def output_dict(self, save_path:str=None) -> dict:
        """
        Output gene dict
        """
        dict = {
            'genes':self.gene_dict,
            'trans':self.trans_dict,
            'proteins':self.protein_dict,
            'promoters':self.promoter_dict,
        }
        # Save
        if save_path is not None:
            JSON.encode(dict, save_path)
        return dict
    
    def output_gex_index(self, skip_mt:bool=False, save_path:str=None):
        """
        Output Index(Gene) for Gene Expression Matrix AnnData
        """
        answer = list()
        for gene, rec in self.gene_dict.items():
            # Skip mitochondrial genes
            if rec['type'] == 'mt' and skip_mt:
                continue
            
            # Append record
            answer.append({
                'id': gene,
                'name': rec['name'],
                'type': rec['type'],
                'chr': rec['chr'],
                'start': rec['start'],
                'end': rec['end'],
                'strand': rec['strand'],
                'promoters': ''.join(
                    [str(e)+';' for e in rec['promoters']]
                )[:-1],
            })
        
        # Convert to DataFrame
        answer = pd.DataFrame(answer)
        answer.set_index('id', inplace=True)
        # Sort genes with TF genes at the top
        tf_genes = answer[answer['type'] == 'tf'].index
        non_tf_genes = answer[answer['type'] != 'tf'].index
        sorted_genes = list(tf_genes) + list(non_tf_genes)
        answer = answer.reindex(sorted_genes)
        # Save as AnnData
        answer = ad.AnnData(var = answer,)
        answer.uns['n_tf'] = len(tf_genes)

        # Adding MT tag if keeping MT genes
        if not skip_mt:
            answer.var['mt'] = [
                True if ele == 'mt' else False for ele in answer.var['type']
            ]
        
        # Save
        if save_path is not None:
            answer.write_h5ad(
                save_path,
                compression = hdf5plugin.FILTERS["zstd"]
            )
        return answer

    def __load_genes(self, remove_weird:bool=True, exempt_chr:dict=None):
        """
        Initialize gene dict by gene records
        """
        data = dict()
        with gzip.open(self.gff_path, 'rt') as gff_file:
            for index, line in enumerate(gff_file):
                line = line.split('\t')
                # Skip non-record lines
                if len(line) != 9: continue
                
                # Gene Records
                if line[2] in self.gene_types:
                    attr = self.__pattern_attr(line[8])
                    assert 'gene_id' in attr
                    assert attr['gene_id'] not in data

                    # Skip weird genes
                    if remove_weird:
                        if line[0][0].isdigit() == False and \
                            line[0].upper() not in exempt_chr:
                            continue

                    data[attr['gene_id']] = {
                        'name': attr['Name'] if 'Name' in attr else None,
                        'alliases_name': list(),
                        'chr':line[0],
                        'source':self.gff_path.split('/')[-1],
                        'type':line[2],
                        'start':int(line[3]),
                        'end':int(line[4]),
                        'strand':line[6],
                        'phase':line[7],
                        'attr':attr,
                        'transcripts':list(),
                        'proteins':list(),
                    }
                    
                    # Add name to alliases
                    if data[attr['gene_id']]['name'] is not None:
                        name = data[attr['gene_id']]['name']
                        data[attr['gene_id']]['alliases_name'].append(name)
                    
                        # Add TF tag
                        if self.tf_dict is not None and name in self.tf_dict:
                            data[attr['gene_id']]['type'] = 'tf'
                        
                        # Add mitochrondrial tag
                        if line[0].upper() == 'MT':
                            data[attr['gene_id']]['type'] = 'mt'
        return data
    
    def __load_trans(self,):
        """
        Load in transcript records
        """
        answer = dict()
        promoter_dict = dict()

        with gzip.open(self.gff_path, 'rt') as gff_file:
            for index, line in enumerate(gff_file):
                line = line.split('\t')
                # Skip non-record lines
                if len(line) != 9: continue
                
                # RNA Records
                if line[2] not in self.gene_types \
                    and line[2] not in self.trans_structure_types \
                    and line[2] != 'CDS':

                    attr = self.__pattern_attr(line[8])
                    if 'Parent' in attr:
                        parent_id = attr['Parent'].split(':')[-1]

                        # Check if parent gene exists
                        if parent_id in self.gene_dict:
                            assert 'transcript_id' in attr
                            assert line[0] == self.gene_dict[parent_id]['chr']
                            id = attr['transcript_id']
                            rec = {
                                'gene': parent_id,
                                'name': attr['Name']
                                    if 'Name' in attr else None,
                                'chr':line[0],
                                'source':self.gff_path.split('/')[-1],
                                'type':line[2],
                                'tss': int(line[3])
                                    if line[6] == '+' else int(line[4]),
                                'start':int(line[3]),
                                'end':int(line[4]),
                                'strand':line[6],
                                'phase':line[7],
                                'attr':attr,
                                'exons':dict(),
                                'five_prime_UTRs':dict(),
                                'three_prime_UTRs':dict(),
                                'protein':None,
                            }
                            # Update gene dict
                            assert id not in self.gene_dict[
                                parent_id]['transcripts']
                            self.gene_dict[parent_id]['transcripts'].append(id)

                            # Update answer dict
                            assert id not in answer
                            answer[id] = rec

                            # Get promoter region
                            promoter_id, promoter_rec = self.__get_promoter(
                                id,
                                rec,
                                self.promoter_tss_upstream,
                                self.promoter_tss_downstream
                            )
                            answer[id]['promoter'] = promoter_id
                            if promoter_id not in promoter_dict:
                                promoter_dict[promoter_id] = [promoter_rec]
                            else:
                                promoter_dict[promoter_id].append(promoter_rec)

                    ###### Not necessary if having selected gene types ######
                    #     else:
                    #         warnings.warn(f'Parent gene not found:{parent_id}')
                    # else:
                    #     warnings.warn(f'Transcript record without parent gene:{index}')
        return answer, promoter_dict

    def __load_cds(self,):
        """
        Load in CDS records
        """
        answer = dict()

        with gzip.open(self.gff_path, 'rt') as gff_file:
            for index, line in enumerate(gff_file):
                line = line.split('\t')
                # Skip non-record lines
                if len(line) != 9: continue

                # CDS Records
                if line[2] in self.cds_types:
                    attr = self.__pattern_attr(line[8])
                    if 'Parent' in attr:
                        parent_id = attr['Parent'].split(':')[-1]

                        # Check if parent transcript exists
                        if parent_id in self.trans_dict:
                            assert 'protein_id' in attr
                            assert line[0] == self.trans_dict[parent_id]['chr']
                            id = attr['protein_id']
                            gene_id = self.trans_dict[parent_id]['gene']
                            assert gene_id in self.gene_dict
                            cds_rec = {
                                'chr':line[0],
                                'start':int(line[3]),
                                'end':int(line[4]),
                                'strand':line[6],
                                'phase':line[7],
                            }

                            # Update gene dict
                            if id not in self.gene_dict[gene_id]['proteins']:
                                self.gene_dict[gene_id]['proteins'].append(id)

                            # Update transcript dict
                            if self.trans_dict[parent_id]['protein'] is None:
                                self.trans_dict[parent_id]['protein'] = id
                            else:
                                assert self.trans_dict[
                                    parent_id]['protein'] == id
                        
                            # Update answer dict
                            if id not in answer:
                                answer[id] = {
                                    'gene': gene_id,
                                    'transcript':parent_id,
                                    'source':self.gff_path.split('/')[-1],
                                    'cds':list(),
                                }
                            answer[id]['cds'].append(cds_rec)

                    ###### Not necessary if having selected gene types ######
                    #     else:
                    #         warnings.warn(f'Parent transcript not found:{parent_id}')
                    # else:
                    #     warnings.warn(f'CDS record without parent transcript:{index}')

        return answer  
    
    def __pattern_attr(self, attr:str):
        """
        Patternize info from attribution record
        """
        answer = dict()
        for ele in attr.split('\n')[0].split(';'):
            rec = ele.split('=')
            if len(rec) != 2:
                warnings.warn('Weird attribute!')
            
            # Update answer dict
            assert rec[0] not in answer
            answer[rec[0]] = rec[1]
        return answer

    def __load_promoter(self, temp_promoter_dict:dict, remove_mt:bool=False):
        """
        Load in promoter records based on TSS
        """
        answer = dict()
        up = self.promoter_tss_upstream
        down = self.promoter_tss_downstream

        for gene, rec in self.gene_dict.items():
            promoters = dict()
            for trans in rec['transcripts']:
                promoter_id = self.trans_dict[trans]['promoter']
                # Get the chromosome
                chr = promoter_id.split(':')[0]
                if remove_mt and chr == 'chrMT': continue
                if chr not in answer: answer[chr] = dict()
                # Get the promoter record
                for ele in temp_promoter_dict[promoter_id]:
                    if trans == ele['transcript']:
                        record = ele
                        break
                    
                # Update answer dict
                if id not in answer[chr]:
                    answer[chr][promoter_id] = [record]
                else:
                    answer[chr][promoter_id].append(record)
                
                # Update promoter ID list
                promoters[promoter_id] = None

            # Update gene dict
            self.gene_dict[gene]['promoters'] = list(promoters.keys())

        del temp_promoter_dict
        return answer

    def __get_promoter(self, trans_id, trans_rec, up, down):
        """
        Get promoter region based on TSS and strand
        """

        # Get the chromosome
        chr = 'chr' + str(trans_rec['chr']).upper()

        # Get the promoter region
        assert trans_rec['strand'] in ['+', '-']
        record = {
            'gene': trans_rec['gene'],
            'transcript': trans_id,
            'protein':trans_rec['protein'],
            'strand': trans_rec['strand'],
            'tss': trans_rec['tss'],
            'start': trans_rec['tss'] - up \
                if trans_rec['strand']=='+' else trans_rec['tss']-down,
            'end': trans_rec['tss'] + down \
                if trans_rec['strand']=='+' else trans_rec['tss'] + up,
        }
        id = f'{chr}:{record["start"]}-{record["end"]}'
        return id, record
    