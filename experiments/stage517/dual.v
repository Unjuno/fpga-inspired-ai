module windowed #(parameter D=16, POLICY=0, W=$clog2(D), S=D/2)(
    input clk,input reset,input [1:0] req,input [9:0] id0,id1,output [1:0] grant,
    output request,input accept,output [11:0] address,output [W-1:0] ticket,
    input response,input [W-1:0] returned,input [31:0] din,
    output result,output [9:0] tag,output [59:0] sums);
reg [1:0] writing;
reg turn,priority_flow,locked,saved;
reg [8:0] id[0:1],tags[0:1];
wire completed;
assign tag={completed,tags[completed]};
assign grant=req & ~writing & {2{!reset}};
reg [W-2:0] wr[0:1],rd[0:1];
reg [W-1:0] used[0:1];
reg [31:0] data[0:D-1];
reg [8:0] ids[0:D/4-1];
reg [D-1:0] filled;
wire [1:0] first,space;
wire selected=first[turn] ? turn : !turn;
wire [W-1:0] index={selected,rd[selected]};
wire [1:0] term=index[1:0];
wire valid=|first;
wire ready;
wire pop=valid && ready;
genvar g;
generate for(g=0;g<2;g=g+1) begin: front
    assign first[g]=filled[g*S+rd[g]];
    assign space[g]=(used[g]<S || (pop && selected==g));
end endgenerate
wire [1:0] candidates=POLICY==0 ? writing : writing & space;
wire prefer_flow=(POLICY==3 && used[0]!=used[1]) ? used[1]<used[0] : priority_flow;
wire flow=locked ? saved : (candidates[prefer_flow] ? prefer_flow : !prefer_flow);
wire [1:0] send_term=wr[flow][1:0];
assign address={flow,id[flow],send_term};
assign ticket={flow,wr[flow]};
assign request=writing[flow] && !reset && space[flow];
wire push=request && accept;
wire [31:0] unused;
head engine(clk,reset,valid,term==0,term==3,selected,completed,data[index],ready,unused,result,sums);
integer i;
always @(posedge clk) begin
    if(reset) begin
        writing<=0; turn<=0; priority_flow<=0; locked<=0; saved<=0;
        filled<=0; tags[0]<=0; tags[1]<=0;
        for(i=0;i<2;i=i+1) begin wr[i]<=0; rd[i]<=0; used[i]<=0; end
    end else begin
        if(grant[0]) begin writing[0]<=1; id[0]<=id0[8:0]; end
        if(grant[1]) begin writing[1]<=1; id[1]<=id1[8:0]; end
        locked<=request && !accept;
        saved<=flow;
        if(push) begin
            wr[flow]<=wr[flow]+1'b1;
            priority_flow<=(POLICY>=2 || send_term==3) ? !flow : flow;
            if(send_term==3) begin
                ids[ticket>>2]<=id[flow];
                writing[flow]<=0;
            end
        end
        if(response) begin data[returned]<=din; filled[returned]<=1; end
        if(pop) begin
            filled[index]<=0;
            rd[selected]<=rd[selected]+1'b1;
            turn<=term==3 ? !selected : selected;
            if(term==3) tags[selected]<=ids[index>>2];
        end
        for(i=0;i<2;i=i+1)
            used[i]<=used[i]+(push && flow==i)-(pop && selected==i);
    end
end
endmodule
